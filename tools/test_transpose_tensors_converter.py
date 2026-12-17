"""The check of tools/transpose_tensors.py against the converter: a pack that holds the shared expert the other way
round comes out of the tool byte for byte equal to the pack the fixed converter writes.

    python3 -m unittest tools.test_transpose_tensors_converter
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "convert"))
MF = import_module("model_file")
T = import_module("transpose_tensors")
CONVERTER = import_module("test_checkpoint_ergo")

# The shared expert of a MoE layer: the converter writes it [out, in], a pack converted before the fix holds it the
# other way round.
SHARED = [("blk.1.ffn_up_shexp.weight", "layers.1.feed_forward.shared_up_proj"),
          ("blk.1.ffn_down_shexp.weight", "layers.1.feed_forward.shared_down_proj")]


class ConverterParity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_tool_writes_what_the_fixed_converter_writes(self):
        root = self.t / "ckpt"
        _cfg, _ref, tensors = CONVERTER.make_mini_checkpoint(root, np.random.default_rng(7))
        pack = self.t / "fixed.basalt"
        CONVERTER.run_convert(root, pack)

        broken = self.t / "broken.basalt"
        shutil.copyfile(pack, broken)
        model = MF.ModelFile(str(broken))
        meta = json.loads(model.read("meta"))
        gguf_off = model.section("gguf")[0]
        for name, source in SHARED:
            entry = meta["tensors"][name]
            raw = np.asarray(tensors[source][1], dtype="<u2").tobytes()
            self.assertEqual(len(raw), entry["bytes"])
            with open(broken, "r+b") as f:
                f.seek(gguf_off + entry["offset"])
                f.write(raw)

        T.transpose(str(broken), r".*ffn_(up|down)_shexp\.weight", str(self.t / "backup"))

        fixed = MF.ModelFile(str(pack))
        after = MF.ModelFile(str(broken))
        for name, _source in SHARED:
            entry = fixed.read("meta") and json.loads(fixed.read("meta"))["tensors"][name]
            want = fixed.read("gguf")[entry["offset"]:entry["offset"] + entry["bytes"]]
            entry = json.loads(after.read("meta"))["tensors"][name]
            got = after.read("gguf")[entry["offset"]:entry["offset"] + entry["bytes"]]
            self.assertEqual(got, want, name)
            self.assertEqual(entry["shape"], json.loads(fixed.read("meta"))["tensors"][name]["shape"], name)
        for section in after.names():
            self.assertTrue(after.verify(section), section)


if __name__ == "__main__":
    unittest.main()
