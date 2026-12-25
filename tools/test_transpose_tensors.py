"""Tests for tools/transpose_tensors.py: the in-place transpose of a pack's named 2-D tensors.

    python3 -m unittest tools.test_transpose_tensors

Every test builds a small pack of its own (a gguf section with a few tensors, a meta section naming them and one
more section), so a test sees which bytes change, which digests change and what an undo restores.

The contract, as the tool's docstring states it: a pack declares a tensor's shape as [columns, rows] (the GGUF
shape: the loader reads the bytes as rows of columns elements), and the bytes of a tensor in the wrong orientation
are stored the other way round, as columns rows of rows elements. The tool writes them in the declared orientation
and leaves the shape alone, so the loader reads the matrix the bytes held, transposed.

The backup's own concerns are in tools/test_transpose_tensors_backup.py, the recovery and the boundaries in
tools/test_transpose_tensors_recovery.py, and the check against the converter in
tools/test_transpose_tensors_converter.py.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from transpose_tensors_fixtures import (META_PADDING, TENSORS, UPCALL, build_pack, make_symmetric, pack_identity,
                                       raw_bytes, rewrite_meta, rewrite_meta_digest, stored_bytes, transposed_bytes,
                                       transposed_by_hand)

MF = import_module("model_file")
T = import_module("transpose_tensors")
# The part size for the split-pack refusal fixture.
PART_BYTES = 4 << 20


class Transpose(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = build_pack(self.t / "tiny.basalt")
        self.before = self.pack.read_bytes()
        self.meta_before = MF.ModelFile(str(self.pack)).read("meta")

    def tearDown(self):
        self.tmp.cleanup()

    def tensor_bytes(self, name: str) -> bytes:
        """The bytes the pack holds for a tensor now."""
        m = MF.ModelFile(str(self.pack))
        e = json.loads(m.read("meta"))["tensors"][name]
        raw = m.read(e.get("section", "gguf"))
        return raw[e["offset"]:e["offset"] + e["bytes"]]

    def test_transposes_one_tensor(self):
        picked = T.transpose(str(self.pack), r"blk\.0\.ffn_up_shexp\.weight", str(self.t / "backup"))
        self.assertEqual(picked, ["blk.0.ffn_up_shexp.weight"])
        self.assertEqual(self.tensor_bytes("blk.0.ffn_up_shexp.weight"),
                         transposed_bytes("blk.0.ffn_up_shexp.weight"))
        for other in ("blk.1.ffn_up_shexp.weight", "blk.0.ffn_gate_inp.weight", "output.weight"):
            self.assertEqual(self.tensor_bytes(other), stored_bytes(other), other)

    def test_transposes_several_tensors(self):
        picked = T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        self.assertEqual(picked, ["blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"])
        for name in picked:
            self.assertEqual(self.tensor_bytes(name), transposed_bytes(name), name)
        for other in ("blk.0.ffn_gate_inp.weight", "output.weight"):
            self.assertEqual(self.tensor_bytes(other), stored_bytes(other), other)

    def test_the_bytes_are_grouped_as_the_shape_declares(self):
        """A shape of [3, 5] is five rows of three values; the bytes stored as three rows of five become five rows
        of three. The expectation is worked out by index arithmetic, not with the tool's own reshape."""
        T.transpose(str(self.pack), r"blk\.0\.ffn_up_shexp\.weight", str(self.t / "backup"))
        self.assertEqual(self.tensor_bytes("blk.0.ffn_up_shexp.weight"),
                         transposed_by_hand("blk.0.ffn_up_shexp.weight"))

    def test_the_shape_of_a_transposed_tensor_does_not_change(self):
        before = json.loads(self.meta_before)["tensors"]
        T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        after = json.loads(MF.ModelFile(str(self.pack)).read("meta"))["tensors"]
        for name in ("blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"):
            self.assertEqual(after[name]["shape"], before[name]["shape"], name)
            self.assertEqual(after[name]["offset"], before[name]["offset"], name)
            self.assertEqual(after[name]["bytes"], before[name]["bytes"], name)

    def test_dry_run_changes_nothing(self):
        backup = self.t / "backup"
        picked = T.transpose(str(self.pack), UPCALL, str(backup), dry_run=True)
        self.assertEqual(picked, ["blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"])
        self.assertEqual(self.pack.read_bytes(), self.before)
        self.assertFalse(backup.exists())

    def test_the_dry_run_says_what_it_would_do(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(self.pack), UPCALL, str(self.t / "backup"), dry_run=True)
        text = out.getvalue()
        self.assertIn("columns=3, rows=5", text)
        self.assertIn("nothing was changed", text)

    def test_the_backup_holds_what_the_undo_needs(self):
        backup = self.t / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertEqual(sorted(p.name for p in backup.iterdir()),
                         ["header.bin", "manifest.json", "meta.bin", "tensor-0000.bin", "tensor-0001.bin"])
        manifest = json.loads((backup / "manifest.json").read_text())
        self.assertEqual([r["name"] for r in manifest["tensors"]],
                         ["blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"])
        for r in manifest["tensors"]:
            self.assertEqual((backup / r["file"]).read_bytes(), stored_bytes(r["name"]), r["name"])

    def test_undo_restores_every_byte(self):
        backup = self.t / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertNotEqual(self.pack.read_bytes(), self.before)
        T.undo(str(self.pack), str(backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_digests_are_rewritten(self):
        before = MF.ModelFile(str(self.pack))
        digests = {n: before.sections[n][2] for n in before.names()}
        T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        after = MF.ModelFile(str(self.pack))
        self.assertNotEqual(after.sections["gguf"][2], digests["gguf"])
        for name in ("meta", "tokenizer/vocab.json"):
            self.assertEqual(after.sections[name][2], digests[name], name)
        for name in after.names():
            self.assertTrue(after.verify(name), name)

    def test_the_source_identity_moves_and_a_stale_warm_copy_is_refused(self):
        before = pack_identity(MF.ModelFile(str(self.pack)))
        T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        after = pack_identity(MF.ModelFile(str(self.pack)))
        stale = before.hex()                       # what a warm copy of the old bytes records
        self.assertNotEqual(stale, after.hex())    # so the engine refuses that copy
        T.undo(str(self.pack), str(self.t / "backup"))
        self.assertEqual(stale, pack_identity(MF.ModelFile(str(self.pack))).hex())

    def test_a_symmetric_tensor_leaves_the_identity_alone(self):
        """A tensor that is its own transpose leaves the pack's identity as it was, so the old warm copy is still the
        pack's and the tool says nothing about it."""
        pack = build_pack(self.t / "square.basalt", tensors={"blk.0.square.weight": ("BF16", [4, 4], 5)})
        make_symmetric(pack, "blk.0.square.weight")
        before = pack_identity(MF.ModelFile(str(pack)))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(pack), r".*square\.weight", str(self.t / "backup"))
        self.assertEqual(pack_identity(MF.ModelFile(str(pack))), before)
        self.assertNotIn("warm copy", out.getvalue())

    def test_refuses_a_shape_that_is_not_two_whole_numbers(self):
        backup = self.t / "backup"
        for shape in ([None, 2], [1.9, 2], [2.0, 2], ["3", 2], [True, 2], [2, False]):
            with self.subTest(shape=shape):
                pack = build_pack(self.t / "odd_shape.basalt", meta_padding=META_PADDING)
                meta = json.loads(MF.ModelFile(str(pack)).read("meta"))
                meta["tensors"]["blk.0.ffn_up_shexp.weight"]["shape"] = shape
                rewrite_meta(pack, meta)
                before = pack.read_bytes()
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    rc = T.main([str(pack), "--match", UPCALL, "--backup", str(backup)])
                self.assertEqual(rc, 2)
                self.assertIn("not two whole numbers", stderr.getvalue())
                self.assertEqual(pack.read_bytes(), before)
                self.assertFalse(backup.exists())

    def test_refuses_a_pattern_that_matches_nothing(self):
        backup = self.t / "backup"
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), r".*nothing_matches_this.*", str(backup))
        message = str(c.exception)
        self.assertIn("nothing was changed", message)
        self.assertIn("blk.0.ffn_up_shexp.weight", message)
        self.assertNotIn("--dry-run", message)
        self.assertEqual(self.pack.read_bytes(), self.before)
        self.assertFalse(backup.exists())

    def test_refuses_a_tensor_that_is_not_2d(self):
        pack = build_pack(self.t / "one_d.basalt",
                          tensors=dict(TENSORS, **{"blk.0.norm.weight": ("BF16", [4], 5)}))
        before = pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), r".*norm\.weight", str(self.t / "backup"))
        self.assertIn("blk.0.norm.weight", str(c.exception))
        self.assertEqual(pack.read_bytes(), before)

    def test_refuses_a_tensor_it_cannot_copy(self):
        pack = build_pack(self.t / "q8.basalt",
                          tensors={"blk.0.ffn_up_shexp.weight": ("Q8_0", [3, 5], 1)})
        before = pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), UPCALL, str(self.t / "backup"))
        self.assertIn("Q8_0", str(c.exception))
        self.assertEqual(pack.read_bytes(), before)

    def test_refuses_a_tensor_with_a_negative_dimension(self):
        pack = build_pack(self.t / "negative.basalt",
                          tensors={"blk.0.bad.weight": ("BF16", [-3, 5], 1)})
        before = pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), r".*bad\.weight", str(self.t / "backup"))
        self.assertIn("positive", str(c.exception))
        self.assertEqual(pack.read_bytes(), before)

    def test_refuses_two_tensors_with_the_same_bytes(self):
        """Two meta entries that cover the same bytes would each be written: refuse them."""
        pack = build_pack(self.t / "twice.basalt")
        m = MF.ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        meta["tensors"]["blk.0.ffn_up_shexp.weight"]["offset"] = \
            meta["tensors"]["blk.0.ffn_gate_inp.weight"]["offset"]
        raw = json.dumps(meta, separators=(",", ":")).encode()
        off, size = m.section("meta")
        with open(pack, "r+b") as f:
            f.seek(off)
            f.write(raw)
            f.write(b" " * (size - len(raw)))
        rewrite_meta_digest(pack)
        before = pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), r".*weight", str(self.t / "backup"))
        self.assertIn("same bytes", str(c.exception))
        self.assertEqual(pack.read_bytes(), before)

    def test_refuses_a_pack_whose_meta_does_not_match_its_hash(self):
        m = MF.ModelFile(str(self.pack))
        off, _size = m.section("meta")
        with open(self.pack, "r+b") as f:
            f.seek(off + 10)
            f.write(b"X")
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        self.assertIn("meta", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_refuses_a_meta_entry_that_lost_a_field(self):
        """A meta entry without its shape or without its offset: the tool says which, and changes nothing."""
        for field, expected in (("shape", "nothing was changed"), ("offset", "offset")):
            with self.subTest(field=field):
                pack = build_pack(self.t / f"no_{field}.basalt")
                m = MF.ModelFile(str(pack))
                meta = json.loads(m.read("meta"))
                del meta["tensors"]["blk.0.ffn_up_shexp.weight"][field]
                raw = json.dumps(meta, separators=(",", ":")).encode()
                off, size = m.section("meta")
                with open(pack, "r+b") as f:
                    f.seek(off)
                    f.write(raw)
                    f.write(b" " * (size - len(raw)))
                rewrite_meta_digest(pack)
                before = pack.read_bytes()
                with self.assertRaises(ValueError) as c:
                    T.transpose(str(pack), UPCALL, str(self.t / "backup"))
                self.assertIn(expected, str(c.exception))
                self.assertEqual(pack.read_bytes(), before)

    def test_refuses_a_pack_of_parts(self):
        out = self.t / "parts"
        out.mkdir()
        files = MF.resplit(str(self.pack), str(out), PART_BYTES)
        self.assertGreater(len(files), 1)
        with self.assertRaises(ValueError) as c:
            T.transpose(files[0], UPCALL, str(self.t / "backup"))
        self.assertIn("parts", str(c.exception))

    def test_refuses_an_existing_backup_directory(self):
        backup = self.t / "backup"
        backup.mkdir()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertIn("nothing was changed", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_command_line(self):
        backup = self.t / "backup"
        self.assertEqual(T.main([str(self.pack), "--match", UPCALL, "--backup", str(backup)]), 0)
        self.assertEqual(T.main([str(self.pack), "--undo", str(backup)]), 0)
        self.assertEqual(self.pack.read_bytes(), self.before)
        self.assertEqual(T.main([str(self.pack), "--match", r".*nothing.*", "--backup", str(self.t / "b2")]), 2)

    def test_the_page_says_what_the_tool_says(self):
        page = (HERE.parent / "docs" / "model-file.md").read_text(encoding="utf-8")
        section = page.split("## Transpose the tensors of a pack", 1)[1].split("\n## ", 1)[0]
        for phrase in ("--dry-run", "whole name", "remove it", "undo", "warm copy"):
            self.assertIn(phrase, section, phrase)


if __name__ == "__main__":
    unittest.main()
