"""
LC Model Merge (any precision)
------------------------------
Merges two models of the same architecture when they are stored in different
precisions: bf16 / fp16 / fp32 with fp8 (scaled), int8, nvfp4 or GGUF, in either order.

Core ModelMergeSimple patches model2's raw tensors onto model1. With a quantized model2
that hands over packed data plus its scale keys, and a full-precision model1 has nowhere
to put those ('Linear' object has no attribute 'weight_scale'). With a quantized model1
the merge runs but the result is rounded back to model1's format.

Here the quantized side is decoded to full precision first, only real weights that exist
in both models are merged (scale / quant keys are left out), and the full-precision model
becomes the base, so the result stays full precision. Two quantized models merge onto
model1 and the result keeps model1's format (the node says so).
"""

from __future__ import annotations

import re
import sys

import torch

import comfy.lora
import comfy.model_management as mm
import comfy.utils

_QUANT_CLASSES = ("QuantizedTensor", "GGMLTensor")
_SKIP_SUFFIX = ("weight_scale", "weight_scale_2", "input_scale", "pre_quant_scale", "scale_weight",
                "scale_input", "comfy_quant")
# the model's own numbered blocks: blocks.N (Krea 2, H3, Anima), layers.N (MOSS, Z-Image), double_blocks.N then
# single_blocks.N (Flux), input / middle / output_blocks.N (SDXL). Blocks inside a side module are not counted.
_BLOCK = re.compile(r"^diffusion_model\.([a-z_]*blocks?|layers)\.(\d+)\.")
_GROUPS = ("input_blocks", "double_blocks", "joint_blocks", "blocks", "layers", "transformer_blocks", "middle_block",
           "single_blocks", "single_transformer_blocks", "output_blocks")


def _block_numbers(keys):
    """{(group, index): number} over the whole model, in the order the blocks run."""
    found = {(m.group(1), int(m.group(2))) for m in map(_BLOCK.match, keys) if m}
    order = sorted(found, key=lambda g: (_GROUPS.index(g[0]) if g[0] in _GROUPS else len(_GROUPS), g))
    return {g: n for n, g in enumerate(order)}


def _is_quant(t) -> bool:
    if any(c.__name__ in _QUANT_CLASSES for c in type(t).__mro__):
        return True
    return isinstance(t, torch.Tensor) and t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.int8, torch.uint8)


def _gguf_dequant():
    """The GGUF pack's own decoder, if that pack is loaded (its folder name has a hyphen, so look it up)."""
    for name, mod in list(sys.modules.items()):
        if name.endswith("dequant") and hasattr(mod, "dequantize_tensor"):
            return mod.dequantize_tensor
    return None


def _unpack(t, device) -> torch.Tensor:
    """Full-precision copy of one weight, on device."""
    kind = next((c.__name__ for c in type(t).__mro__ if c.__name__ in _QUANT_CLASSES), None)
    if kind == "GGMLTensor":
        fn = _gguf_dequant()
        if fn is None:
            raise RuntimeError("model has GGUF weights but the ComfyUI-GGUF pack is not loaded")
        out = fn(t.to(device), dtype=torch.float32)
    elif kind == "QuantizedTensor":
        try:
            out = t.to(device).dequantize()
        except Exception:
            out = t.dequantize()
    else:
        out = t.to(device, torch.float32)
    return out.to(device)


def _dequant(t, device) -> torch.Tensor:
    """Full-precision copy of one weight, returned as bf16 on the CPU."""
    return _unpack(t, device).to(torch.bfloat16).cpu()


def _unpack_later(t):
    """One quantized weight as a patch core can use: core calls the function when it merges that layer. Unpacking the
    whole model up front kept about 40 GB of RAM busy for MiniMax H3."""
    return (torch.zeros(1), lambda a, **_kw: _unpack(t, a.device).to(a.dtype))


def _param(model, key):
    """The live weight of one layer. model_state_dict() flattens quantized weights into raw numbers plus separate
    scale keys; the layer itself still holds a QuantizedTensor / GGMLTensor that decodes correctly.
    A model a sampler has loaded holds its patches (LoRAs, merges) baked into the layer, with the original kept in
    backup: read that one, like core's get_key_patches, so patches are not counted twice."""
    bk = getattr(model, "backup", {}).get(key)
    if bk is not None:
        return bk.weight
    try:
        return comfy.utils.get_attr(model.model, key)
    except AttributeError:
        return None


def _kind(t) -> str:
    kind = next((c.__name__ for c in type(t).__mro__ if c.__name__ in _QUANT_CLASSES), None)
    if kind == "GGMLTensor":
        return "GGUF"
    if kind == "QuantizedTensor":
        layout = getattr(t, "layout_cls", None) or type(t)
        return f"quantized ({getattr(layout, '__name__', str(layout)).strip('_').replace('Layout', '')})"
    return str(t.dtype).replace("torch.", "")


def _main_weight(model, keys):
    """One weight stored the way most of the model is. Quantized models keep some layers in full precision, so the
    first layer alone can give the wrong answer."""
    size, sample = {}, {}
    for k in keys:
        if not k.endswith(".weight"):
            continue
        t = _param(model, k)
        if t is None or getattr(t, "ndim", 0) != 2:
            continue
        kind = _kind(t)
        size[kind] = size.get(kind, 0) + t.numel()
        sample.setdefault(kind, t)
    return sample[max(size, key=size.get)] if size else None


def _precision(model, keys) -> str:
    t = _main_weight(model, keys)
    return "unknown" if t is None else _kind(t)


def _quantized(model, keys) -> bool:
    t = _main_weight(model, keys)
    return t is not None and _is_quant(t)


def _parse_blocks(text: str):
    vals = []
    for part in str(text or "").replace("\n", ",").split(","):
        part = part.strip()
        if part:
            vals.append(max(0.0, min(1.0, float(part))))
    return vals


_TABLE = "diffusion_model.adaln_t_table"


def _patched(model, key, device):
    """One weight in float32 with the model's own patches (LoRAs, earlier merges) applied."""
    t = _param(model, key)
    w = (_dequant(t, device) if _is_quant(t) else t).to(device, torch.float32)
    extra = (getattr(model, "patches", {}) or {}).get(key)
    return comfy.lora.calculate_weight(list(extra), w.clone(), key) if extra else w


def _h3_timestep(base, other, keys, device):
    """Pruned MiniMax H3 files keep the timestep as a small table (8 columns) that every adaln_proj layer reads, and two
    files can hold the same table in different coordinates. Mixing table with table and layer with layer then scrambles
    the timestep (3x the size of the signal for stock FL2VA + a 10Eros file). So: keep the base's table and rewrite the
    other model's adaln layers for it.
    Returns (weights to use for "other", keys to leave as the base has them, note)."""
    adaln = [k for k in keys if ".adaln_proj." in k]
    ta, tb = _param(base, _TABLE), _param(other, _TABLE)
    if ta is None and tb is None:
        return {}, set(), ""
    if ta is None or tb is None or ta.shape != tb.shape:
        return {}, {_TABLE, *adaln}, "timestep layers kept from the base: one model is full, the other pruned"
    ta, tb = ta.detach().to("cpu", torch.float64), tb.detach().to("cpu", torch.float64)
    if torch.equal(ta, tb):
        return {}, set(), ""
    a = torch.cat([ta, torch.ones(len(ta), 1, dtype=torch.float64)], 1)
    r = torch.linalg.pinv(a) @ tb  # tb = ta @ r[:-1] + r[-1]
    if float((a @ r - tb).norm() / tb.norm()) > 0.02:
        return {}, {_TABLE, *adaln}, "timestep layers kept from the base: the two timestep tables do not convert"
    r = r.to(device, torch.float32)
    out = {}
    for k in adaln:
        if not k.endswith(".weight"):
            continue
        kb = k[:-len("weight")] + "bias"
        if _param(other, k) is None or _param(other, kb) is None:
            continue
        w, b = _patched(other, k, device), _patched(other, kb, device)
        out[k], out[kb] = (w @ r[:-1].T).cpu(), (b + w @ r[-1]).cpu()
    return out, {_TABLE}, "timestep layers converted to the base's table"


def merge_models(model1, model2, share2, title):
    """Merge with share2(key) = how much of model2 a weight gets (0 to 1). Returns (model, info for the report)."""
    k1 = [k for k in model1.model_state_dict(filter_prefix="diffusion_model.") if not k.endswith(_SKIP_SUFFIX)]
    k2 = [k for k in model2.model_state_dict(filter_prefix="diffusion_model.") if not k.endswith(_SKIP_SUFFIX)]
    p1, p2 = _precision(model1, k1), _precision(model2, k2)
    q1, q2 = _quantized(model1, k1), _quantized(model2, k2)

    # the full-precision model is the base, so the result is not rounded to a quantized format
    swapped = q1 and not q2
    base, other, keys_base = (model2, model1, k2) if swapped else (model1, model2, k1)
    device = mm.get_torch_device()
    converted, keep, note = _h3_timestep(base, other, keys_base, device)
    groups: dict[float, dict] = {}
    merged = skipped = baked = 0
    other_patches = getattr(other, "patches", {}) or {}  # LoRAs and earlier merges on the patched-in model
    for key in keys_base:
        if key in keep:
            continue
        t_base, t_other = _param(base, key), _param(other, key)
        if t_base is None or t_other is None:
            continue
        if tuple(t_other.shape) != tuple(t_base.shape):
            skipped += 1
            continue
        merged += 1
        s = share2(key)
        s = round(1.0 - s if swapped else s, 6)  # the patch source is "other": model1 when swapped
        if s <= 0.0:
            continue
        extra = other_patches.get(key)
        if key in converted:  # already holds the other model's patches
            patch = (converted[key],)
        else:
            # the list form is the one core's own merge nodes use: weight + patches, worked out when the layer is merged
            if _is_quant(t_other):
                patch = [_unpack_later(t_other)] + list(extra or [])
            else:
                patch = [(t_other, lambda a, **_kw: a)] + list(extra) if extra else (t_other,)
        groups.setdefault(s, {})[key] = patch
        baked += bool(extra)

    if merged < 0.5 * max(1, sum(1 for k in keys_base if k.endswith(".weight"))):
        raise ValueError(f"{title}: only {merged} matching weights. Are model1 and model2 the same architecture?")

    out = base.clone()
    for s, patches in groups.items():
        out.add_patches(patches, s, 1.0 - s)

    result = (p2 if swapped else p1) if not (q1 and q2) else p1
    lines = [f"model1: {p1}   model2: {p2}",
             f"base: {'model2 (model1 is quantized)' if swapped else 'model1'}   result: {result}",
             f"merged {merged} weights" + (f", skipped {skipped} (shape mismatch)" if skipped else "")]
    if note:
        lines.append(note)
    if q1 and q2:
        lines.append("both models are quantized: the result is rounded back to model1's format")
    if baked:
        lines.append(f"LoRAs / patches on {'model1' if swapped else 'model2'}: included ({baked} weights)")
    return out, lines


class LCModelMergeAny:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model1": ("MODEL", {"tooltip": "Any precision: bf16, fp16, fp32, fp8, int8, nvfp4 or GGUF."}),
                "model2": ("MODEL", {"tooltip": "Same architecture as model1, any precision."}),
                "ratio": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                          "tooltip": "0 = all model1, 1 = all model2, 0.5 = half and half."}),
            },
            "optional": {
                "block_ratios": ("STRING", {"default": "", "multiline": False,
                                 "tooltip": "Optional per-block ratios for models with numbered blocks (Krea 2 has 28): "
                                            "comma list, block 0 first, same scale as ratio. Flux counts its double "
                                            "blocks first, then the single ones. Layers outside the blocks, and blocks "
                                            "past the end of the list, use ratio. Empty = ratio everywhere."}),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "merge"
    CATEGORY = "LC Modelbuilder"
    DESCRIPTION = ("Merges two models stored in different precisions (bf16 with fp8, int8, nvfp4 or GGUF, in either "
                   "order). The quantized one is decoded to full precision first and the full-precision model is the "
                   "base, so the result stays full precision. Save it with LC Diffusion Model Save.")

    def merge(self, model1, model2, ratio, block_ratios=""):
        title = "LC Model Merge (any precision)"
        blocks = _parse_blocks(block_ratios)
        numbers = _block_numbers(model1.model_state_dict(filter_prefix="diffusion_model.")) if blocks else {}
        if blocks and not numbers:
            raise ValueError(f"{title}: this model has no numbered blocks, so block_ratios can't be used. Clear it to "
                             "merge with ratio.")

        def share2(key):
            m = _BLOCK.match(key) if blocks else None
            n = numbers.get((m.group(1), int(m.group(2))), len(blocks)) if m else len(blocks)
            return blocks[n] if n < len(blocks) else ratio

        out, lines = merge_models(model1, model2, share2, title)
        if blocks:
            lines.append(f"block ratios: {len(blocks)} values for {len(numbers)} blocks"
                         + (f", the other {len(numbers) - len(blocks)} use ratio" if len(blocks) < len(numbers) else "")
                         + (f", {len(blocks) - len(numbers)} not used" if len(blocks) > len(numbers) else ""))
        report = "\n".join(lines)
        print(f"[{title}] " + report.replace("\n", " | "))
        return (out, report)


NODE_CLASS_MAPPINGS = {"LCModelMergeAny": LCModelMergeAny}
NODE_DISPLAY_NAME_MAPPINGS = {"LCModelMergeAny": "LC Model Merge (any precision)"}
