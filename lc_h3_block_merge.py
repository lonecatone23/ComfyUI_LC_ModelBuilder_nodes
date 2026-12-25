"""
LC H3 Block Merge Advanced
--------------------------
The Krea2 Block Merge Advanced for MiniMax H3: a draggable ratio curve over H3's 50 blocks plus sliders for the named
parts outside them (video in, audio in, prompt in, prompt refiner, final layer). The merge itself is the one in LC Model
Merge (any precision): bf16 and int8 mix, and the timestep layers of two pruned files are brought onto one table first.
Core has no H3 merge node.

Presets save under web/h3_block_presets/ as {name, blocks, named}.json.
"""

from __future__ import annotations

import os
import re

from .lc_krea2_block_merge import (LCKrea2BlockMergeAdvanced, _PACK, _preset_choices, _save_preset,
                                   lerp_curve, parse_curve)
from .lc_model_merge_any import merge_models

_N = 50
_PRESET_DIR = os.path.join(_PACK, "web", "h3_block_presets")
_BLOCK = re.compile(r"^diffusion_model\.blocks\.(\d+)\.")

_NAMED_PREFIXES = [
    ("video_patch_proj.", "video_in"),
    ("audio_patch_proj.", "audio_in"),
    ("condition_proj.", "text_in"),
    ("token_refiner.", "text_refiner"),
    ("final_layer.", "final_layer"),
]
_NAMED_KEYS = [key for _, key in _NAMED_PREFIXES]
_NAMED_TOOLTIPS = {
    "video_in": "video_patch_proj. Turns the video latent into tokens, before block 0.",
    "audio_in": "audio_patch_proj. Turns the sound latent into tokens, before block 0.",
    "text_in": "condition_proj. Maps the text encoder's output into the model (how the prompt is read).",
    "text_refiner": "token_refiner. Two small blocks that work on the prompt before block 0.",
    "final_layer": "final_layer. Video and sound output, after block 49.",
}
_BUILTIN_PRESET_NAMES = ["50_50", "model2_early", "model2_middle", "model2_late"]


class LCH3BlockMergeAdvanced(LCKrea2BlockMergeAdvanced):
    @classmethod
    def INPUT_TYPES(cls):
        old = super().INPUT_TYPES()["required"]
        req = {"model1": ("MODEL", {"tooltip": "Ratio 0 side. Any precision: bf16, fp8, int8 or GGUF."}),
               "model2": ("MODEL", {"tooltip": "Ratio 1 side. Any precision. Merge pruned with pruned, full with full."})}
        req["preset"] = (_preset_choices(_PRESET_DIR, _BUILTIN_PRESET_NAMES),
                         {"default": "50_50",
                          "tooltip": "Bundled: 50_50, model2_early (blocks 0-16 from model2), model2_middle (17-33), "
                                     "model2_late (34-49), plus anything you save. Loading one sets the curve and the named "
                                     "sliders. Custom keeps what you dragged."})
        for k in ("edit_mode", "smooth_radius"):
            req[k] = old[k]
        req["blocks_curve"] = ("STRING", {"default": ", ".join(["0.5"] * _N), "multiline": False,
                                          "tooltip": f"Comma list of {_N} ratios (blocks.0. - blocks.{_N - 1}.). "
                                                     "0 = model1, 1 = model2. Drag the graph to set it."})
        for _prefix, key in _NAMED_PREFIXES:
            req[key] = ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": _NAMED_TOOLTIPS[key]})
        req["save_name"] = ("STRING", {"default": "", "tooltip": "Filename under web/h3_block_presets/ (no extension)."})
        req["save_curve"] = ("BOOLEAN", {"default": False, "tooltip": "On run, write save_name.json into web/h3_block_presets/."})
        return {"required": req}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    CATEGORY = "LC ModelBuilder/MiniMax H3"
    DESCRIPTION = (
        "MiniMax H3 merge with a draggable per-block ratio curve across the 50 blocks, plus sliders for the named parts "
        "outside them (video in, audio in, prompt in, prompt refiner, final layer). Mixes precisions, bf16 with int8 "
        "included, and lines up the timestep layers of pruned files. Save it with LC Diffusion Model Save."
    )

    def merge_advanced(self, model1, model2, preset="Custom", edit_mode="smooth", smooth_radius=2, blocks_curve="",
                       save_name="", save_curve=False, **named):
        blocks = parse_curve(blocks_curve)
        if len(blocks) != _N:
            blocks = lerp_curve(blocks, _N) if len(blocks) >= 2 else [0.5] * _N
        named_vals = {key: float(named.get(key, 0.5)) for key in _NAMED_KEYS}
        if save_curve and str(save_name).strip():
            try:
                _save_preset(save_name, blocks, named_vals, _PRESET_DIR)
            except OSError as e:
                print(f"[LC Modelbuilder] block merge preset save failed: {e}")
        title = "LC H3 Block Merge Advanced"
        keys = model1.model_state_dict(filter_prefix="diffusion_model.")
        found = {int(m.group(1)) for m in map(_BLOCK.match, keys) if m}
        if len(found) != _N:
            raise ValueError(f"{title}: model1 has {len(found)} blocks, MiniMax H3 has {_N}.")
        average = sum(blocks) / _N  # anything without a slider of its own

        def share2(key):
            m = _BLOCK.match(key)
            if m:
                return max(0.0, min(1.0, float(blocks[int(m.group(1))])))
            name = key[len("diffusion_model."):]
            return next((named_vals[k] for p, k in _NAMED_PREFIXES if name.startswith(p)), average)

        out, lines = merge_models(model1, model2, share2, title)
        report = "\n".join(lines)
        print(f"[{title}] " + report.replace("\n", " | "))
        return (out, report)


NODE_CLASS_MAPPINGS = {"LCH3BlockMergeAdvanced": LCH3BlockMergeAdvanced}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3BlockMergeAdvanced": "LC H3 Block Merge Advanced"}
