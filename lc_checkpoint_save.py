"""
LC Checkpoint Save
-------------------
All-in-one checkpoint saver: model + clip + vae, all required -- a
"checkpoint" means a real AIO file, not a model-only export. For a
diffusion-model-only save, see LC Diffusion Model Save
(lc_diffusion_model_save.py), which imports build_save_metadata() from
here rather than duplicating the metadata logic.

Reuses ComfyUI core's own comfy.sd.save_checkpoint() for the actual file
write, and copies core's CheckpointSave node's modelspec-metadata
detection verbatim (see comfy_extras/nodes_model_merging.py's own
save_checkpoint() helper) so this produces the same file format and
metadata core's stock "Save Checkpoint" node does.

Two per-node controls core's stock node doesn't offer:

- enabled: skip the save entirely (no file written) without physically
  bypassing the node. Convert to an input to gate it from a switch
  elsewhere in the graph -- useful since a save node has no outputs, so
  there's nothing for ComfyUI's native bypass to pass through.
- embed_workflow: per-save override for whether the prompt/workflow JSON
  goes into the file's metadata, independent of the global
  --disable-metadata launch flag core's own node is stuck reading.
"""

from __future__ import annotations

import contextlib
import json
import os

import torch

import comfy.sd
import comfy.model_base
import comfy.model_sampling
import folder_paths


@contextlib.contextmanager
def _whole_number_weights():
    """Core wraps every piece of a quantized weight in a Parameter that asks for gradients, which torch refuses for whole
    numbers, so saving an int8 model stops with "Only Tensors of floating point ... can require gradients"."""
    import comfy.model_patcher

    piece = getattr(comfy.model_patcher, "LazyCastingParamPiece", None)
    if piece is None or "__new__" not in vars(piece):  # another ComfyUI version
        yield
        return
    original = vars(piece)["__new__"]  # the object itself, so ComfyUI gets back exactly what it had
    piece.__new__ = staticmethod(lambda cls, caster, state_dict_key, tensor: torch.nn.Parameter.__new__(
        cls, tensor, requires_grad=False))
    try:
        yield
    finally:
        piece.__new__ = original


def save_checkpoint(output_path, model, clip=None, vae=None, metadata=None, extra_keys=None):
    """comfy.sd.save_checkpoint(), with mxfp8 scales written as U8. safetensors writes float8_e8m0fnu as "F8_E8M0", a
    dtype ComfyUI's own loader doesn't know yet (KeyError: 'F8_E8M0' when loading a model saved from an mxfp8 file).
    Same bytes as U8, the way LC Model Quantize and the released mxfp8 files store them; ComfyUI views them back."""
    import comfy.utils

    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    original = comfy.utils.save_torch_file

    def save_torch_file(sd, ckpt, metadata=None):
        if e8m0 is not None:
            sd = {k: (v.view(torch.uint8) if isinstance(v, torch.Tensor) and v.dtype == e8m0 else v) for k, v in sd.items()}
        return original(sd, ckpt, metadata=metadata)

    from .lc_round import random_rounding_for_save

    comfy.utils.save_torch_file = save_torch_file
    try:
        with _whole_number_weights(), random_rounding_for_save():  # merged / LoRA-patched bf16 weights keep small changes
            comfy.sd.save_checkpoint(output_path, model, clip, vae, metadata=metadata, extra_keys=extra_keys or {})
    finally:
        comfy.utils.save_torch_file = original


def build_save_metadata(model, filename, counter, embed_workflow, prompt, extra_pnginfo):
    """Shared with LCDiffusionModelSave. Mirrors core's own save_checkpoint()
    helper in comfy_extras/nodes_model_merging.py -- modelspec detection plus
    the embed_workflow-gated prompt/workflow metadata. Returns (metadata, extra_keys)."""
    metadata = {}
    enable_modelspec = True
    if isinstance(model.model, comfy.model_base.SDXL):
        if isinstance(model.model, comfy.model_base.SDXL_instructpix2pix):
            metadata["modelspec.architecture"] = "stable-diffusion-xl-v1-edit"
        else:
            metadata["modelspec.architecture"] = "stable-diffusion-xl-v1-base"
    elif isinstance(model.model, comfy.model_base.SDXLRefiner):
        metadata["modelspec.architecture"] = "stable-diffusion-xl-v1-refiner"
    elif isinstance(model.model, comfy.model_base.SVD_img2vid):
        metadata["modelspec.architecture"] = "stable-video-diffusion-img2vid-v1"
    elif isinstance(model.model, comfy.model_base.SD3):
        metadata["modelspec.architecture"] = "stable-diffusion-v3-medium"
    else:
        enable_modelspec = False

    if enable_modelspec:
        metadata["modelspec.sai_model_spec"] = "1.0.0"
        metadata["modelspec.implementation"] = "sgm"
        metadata["modelspec.title"] = "{} {}".format(filename, counter)

    extra_keys = {}
    model_sampling = model.get_model_object("model_sampling")
    if isinstance(model_sampling, comfy.model_sampling.ModelSamplingContinuousEDM):
        if isinstance(model_sampling, comfy.model_sampling.V_PREDICTION):
            extra_keys["edm_vpred.sigma_max"] = torch.tensor(model_sampling.sigma_max).float()
            extra_keys["edm_vpred.sigma_min"] = torch.tensor(model_sampling.sigma_min).float()

    if model.model.model_type == comfy.model_base.ModelType.EPS:
        metadata["modelspec.predict_key"] = "epsilon"
    elif model.model.model_type == comfy.model_base.ModelType.V_PREDICTION:
        metadata["modelspec.predict_key"] = "v"
        extra_keys["v_pred"] = torch.tensor([])
        if getattr(model_sampling, "zsnr", False):
            extra_keys["ztsnr"] = torch.tensor([])

    if embed_workflow:
        metadata["prompt"] = json.dumps(prompt) if prompt is not None else ""
        if extra_pnginfo is not None:
            for x in extra_pnginfo:
                metadata[x] = json.dumps(extra_pnginfo[x])

    return metadata, extra_keys


ENABLED_INPUT = (
    "BOOLEAN",
    {
        "default": True,
        "tooltip": "Off = skip the save entirely (no file written), without physically bypassing the "
        "node. Convert to an input to gate saving from a switch elsewhere in the graph.",
    },
)

EMBED_WORKFLOW_INPUT = (
    "BOOLEAN",
    {
        "default": True,
        "tooltip": "Include the prompt and workflow JSON in the saved file's metadata. Turn off before "
        "sharing/publishing a checkpoint if you don't want your exact node graph attached.",
    },
)


METADATA_INPUT = (
    ["keep all", "necessary only"],
    {
        "default": "keep all",
        "tooltip": "keep all = everything this save normally writes (with embed_workflow on, your whole node graph). "
        "necessary only = just what loading needs (quant settings, if any) plus the architecture and trigger words: "
        "no workflow, no training details, no titles or edit notes. Use it before sharing a file.",
    },
)
# load-critical fields (other tools' quant formats keep their layer setup here) and the two that help whoever uses it
_NECESSARY = ("_quantization_metadata", "format", "modelspec.architecture", "modelspec.trigger_phrase")
# what ComfyUI itself reads to load a model: LTX / PDD settings, MiniMax H3 still VAEs and ControlNets, TAEs, Anima LLLite
_LOAD_KEYS = ("_quantization_metadata", "config", "tae_latent_channels", "h3_t1_direct", "h3_t1_output_slice",
              "control_blocks_places", "inpaint_masked_pixel_mode", "minimax_h3_fun_controlnet")


def needed_to_load(key):
    return key in _LOAD_KEYS or key.startswith("lllite.")


def trim_metadata(meta, mode):
    """meta as is for 'keep all'; for 'necessary only' just the fields above, trigger words carried over from Kohya's
    tag table so LoRA loaders still find them."""
    if mode != "necessary only":
        return meta
    meta = meta or {}
    out = {k: v for k, v in meta.items() if k in _NECESSARY or needed_to_load(k)}
    if "modelspec.trigger_phrase" not in out:
        words = meta.get("ss_trigger_word")
        if not words and meta.get("ss_tag_frequency"):
            try:
                counts = {}
                for tags in json.loads(meta["ss_tag_frequency"]).values():
                    for tag, c in (tags or {}).items():
                        counts[tag] = counts.get(tag, 0) + int(c)
                words = ", ".join(t for t, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:8])
            except (ValueError, TypeError, AttributeError):
                words = None
        if words:
            out["modelspec.trigger_phrase"] = str(words)
    return out


def workflow_metadata(prompt, extra_pnginfo):
    """The prompt / workflow JSON a save node embeds when embed_workflow is on (same keys as the model saves)."""
    meta = {"prompt": json.dumps(prompt) if prompt is not None else ""}
    for x in extra_pnginfo or {}:
        meta[x] = json.dumps(extra_pnginfo[x])
    return meta


class LCCheckpointSave:
    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Diffusion model to save."}),
                "clip": ("CLIP", {"tooltip": "Required -- a checkpoint is an all-in-one file."}),
                "vae": ("VAE", {"tooltip": "Required -- a checkpoint is an all-in-one file."}),
                "filename_prefix": (
                    "STRING",
                    {"default": "checkpoints/LC_ModelBuilder", "tooltip": "Subfolder/prefix under the output directory."},
                ),
                "enabled": ENABLED_INPUT,
                "embed_workflow": EMBED_WORKFLOW_INPUT,
            },
            "optional": {"metadata": METADATA_INPUT},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "LC ModelBuilder"
    DESCRIPTION = (
        "Save an all-in-one checkpoint (model + clip + vae, all required). Reuses ComfyUI core's own "
        "comfy.sd.save_checkpoint() and modelspec-metadata detection -- same file format core's Save "
        "Checkpoint node produces. Adds an enabled toggle (skip the save without bypassing the node, "
        "since a save node has no outputs to pass through) and a per-save embed_workflow toggle, "
        "independent of the global --disable-metadata launch flag. For a diffusion-model-only file, use "
        "LC Diffusion Model Save instead."
    )

    def save(self, model, clip, vae, filename_prefix, enabled=True, embed_workflow=True, metadata="keep all",
             prompt=None, extra_pnginfo=None):
        if not enabled:
            return {}

        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir
        )
        meta, extra_keys = build_save_metadata(model, filename, counter, embed_workflow, prompt, extra_pnginfo)
        meta = trim_metadata(meta, metadata)

        output_path = f"{filename}_{counter:05}_.safetensors"
        output_path = os.path.join(full_output_folder, output_path)

        save_checkpoint(output_path, model, clip, vae, metadata=meta, extra_keys=extra_keys)
        return {}


NODE_CLASS_MAPPINGS = {"LCCheckpointSave": LCCheckpointSave}
NODE_DISPLAY_NAME_MAPPINGS = {"LCCheckpointSave": "LC Checkpoint Save"}
