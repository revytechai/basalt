"""The check of tools/transpose_tensors.py against the converter: a pack that holds the shared expert the other way
round comes out of the tool byte for byte equal to the pack the fixed converter writes.

    python3 -m unittest tools.test_transpose_tensors_converter
"""
from __future__ import annotations

import hashlib
import json
import re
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
from transpose_tensors_fixtures import rewrite_digests

MF = import_module("model_file")
T = import_module("transpose_tensors")
CONVERTER = import_module("test_checkpoint_ergo")

# In the older orientation, shared projections held the checkpoint's [in, out] bytes.
SHARED = re.compile(r"blk\.[0-9]+\.ffn_(up|down)_shexp\.weight")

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
        selected = {name: source for name, (_, _, source, _) in CONVERTER.expected_table().items()
                    if SHARED.fullmatch(name)}
        self.assertTrue(selected)
        with open(broken, "r+b") as f:
            for name, source in selected.items():
                entry = meta["tensors"][name]
                raw = np.asarray(tensors[source][1], dtype="<u2").tobytes()
                self.assertEqual(len(raw), entry["bytes"])
                f.seek(gguf_off + entry["offset"])
                f.write(raw)

        rewrite_digests(broken, {"gguf"})
        before = _digest(broken)
        backup = self.t / "backup"
        self.assertEqual(T.transpose(str(broken), SHARED.pattern, str(backup)), sorted(selected))
        self.assertEqual(_digest(broken), _digest(pack))
        T.undo(str(broken), str(backup))
        self.assertEqual(_digest(broken), before)


def _digest(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    unittest.main()
