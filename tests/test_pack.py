"""Tests for this pack. No GPU, no models, nothing to install. From the ComfyUI_windows_portable folder:

    python_embeded\\python.exe -s ComfyUI\\custom_nodes\\ComfyUI_LC_ModelBuilder_nodes\\tests\\test_pack.py
"""
import ast
import contextlib
import importlib
import io
import os
import sys
import tempfile
import types
import unittest

PACK = os.path.abspath(os.environ.get("LC_TEST_PACK") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
COMFY = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.argv = [sys.argv[0], "--cpu"]  # ComfyUI reads its settings from here
sys.path.insert(0, COMFY)
import comfy.options

comfy.options.enable_args_parsing()
_pkg = types.ModuleType("lc_pack")  # the pack without its __init__: no server, no banner, no routes
_pkg.__path__ = [PACK]
sys.modules["lc_pack"] = _pkg


def load(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return importlib.import_module("lc_pack." + name)


def said(fn, *args, **kwargs):
    """(what fn returned, what it printed)"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = fn(*args, **kwargs)
    return result, out.getvalue()


def broken(*args, **kwargs):
    raise OSError("disk full")


class TypedCurves(unittest.TestCase):
    """A typo used to be dropped, which moved every weight after it up one block."""

    def test_block_merge(self):
        m = load("lc_krea2_block_merge")
        self.assertEqual(m.parse_curve("[0, 0.5,\n1]"), [0.0, 0.5, 1.0])
        self.assertEqual(m.parse_curve("0.5, , 1,"), [0.5, 1.0])
        self.assertEqual(m.parse_curve(""), [])
        self.assertEqual(m.parse_curve(None), [])
        for bad in ("0.1, 0.2, 0.8x, 0.4", [0.1, 0.2, "0.8x"]):
            with self.assertRaisesRegex(ValueError, "value 3 .*0.8x"):
                m.parse_curve(bad)

    def test_every_block_merge_node_stops(self):
        for module, cls in (("lc_krea2_block_merge", "LCKrea2BlockMergeAdvanced"), ("lc_anima_block_merge", None),
                            ("lc_h3_block_merge", None), ("lc_moss_block_merge", None)):
            m = load(module)
            node = getattr(m, cls) if cls else next(c for c in m.NODE_CLASS_MAPPINGS.values() if hasattr(c, "merge_advanced"))
            fn = getattr(node(), "merge_advanced", None) or getattr(node(), node.FUNCTION)
            with self.subTest(module), self.assertRaisesRegex(ValueError, "0.8x"):
                fn(None, None, blocks_curve="0.1, 0.8x, 0.3")

    def test_lora_editor_and_merger(self):
        e, g = load("lc_krea2_lora_editor"), load("lc_krea2_lora_merge")
        n = e.NUM_BLOCKS
        good = [round(i / n, 3) for i in range(n)]
        self.assertEqual(e._parse_curve(", ".join(map(str, good))), good)
        self.assertEqual(e._parse_curve("[0.5, 0.25]")[:3], [0.5, 0.25, 1.0])
        self.assertEqual(e._parse_curve(""), [1.0] * n)
        for fn in (e._parse_curve, g._parse01):
            with self.assertRaisesRegex(ValueError, "weight 2 .*0.8x"):
                fn("0.1, 0.8x, 0.3")


class Source(unittest.TestCase):
    def test_every_file_compiles(self):
        for name in sorted(os.listdir(PACK)):
            if name.endswith(".py"):
                with open(os.path.join(PACK, name), encoding="utf-8") as f:
                    ast.parse(f.read(), name)

    def test_a_route_that_fails_to_load_says_so(self):
        """Buttons and panels that die at startup must leave a line in the console."""
        silent = []
        for name in sorted(os.listdir(PACK)):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(PACK, name), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for node in tree.body:
                if isinstance(node, ast.Try) and "PromptServer" in ast.dump(node):
                    silent += [f"{name}:{h.lineno}" for h in node.handlers if all(isinstance(x, ast.Pass) for x in h.body)]
        self.assertEqual(silent, [])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], "-v"])
