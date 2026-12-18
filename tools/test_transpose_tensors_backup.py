"""Tests for the backup of tools/transpose_tensors.py: what it holds, that the undo is bound to the pack it was made
from, and that a backup whose records do not agree with its own meta is refused.

    python3 -m unittest tools.test_transpose_tensors_backup
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from transpose_tensors_fixtures import BYTE_MASK, TENSORS, UPCALL, build_pack, raw_bytes, stored_bytes

MF = import_module("model_file")
T = import_module("transpose_tensors")


def _manifest(backup: Path) -> dict:
    """The backup's manifest."""
    return json.loads((backup / "manifest.json").read_text())


def _write_manifest(backup: Path, manifest: dict) -> None:
    """The backup's manifest, changed."""
    (backup / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def _change_a_tensor(pack: Path, name: str) -> None:
    """A tensor's bytes changed after the transpose: the pack is no longer the one the backup made."""
    m = MF.ModelFile(str(pack))
    entry = json.loads(m.read("meta"))["tensors"][name]
    offset = m.section("gguf")[0] + entry["offset"]
    with open(pack, "r+b") as f:
        f.seek(offset)
        current = f.read(entry["bytes"])
        f.seek(offset)
        f.write(bytes(~b & BYTE_MASK for b in current))


class Backup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = build_pack(self.t / "tiny.basalt")
        self.before = self.pack.read_bytes()
        self.backup = self.t / "backup"

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_backup_holds_a_file_per_tensor(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        manifest = _manifest(self.backup)
        self.assertEqual([r["file"] for r in manifest["tensors"]], ["tensor-0000.bin", "tensor-0001.bin"])
        for rec in manifest["tensors"]:
            self.assertEqual((self.backup / rec["file"]).read_bytes(), stored_bytes(rec["name"]), rec["name"])

    def test_a_tensor_named_after_a_structural_file_does_not_overwrite_it(self):
        """A tensor called "header" must not land on the backup's header."""
        tensors = dict(TENSORS)
        tensors["header"] = ("BF16", [3, 5], 9)
        pack = build_pack(self.t / "header.basalt", tensors=tensors)
        T.transpose(str(pack), r"header", str(self.backup))
        manifest = _manifest(self.backup)
        self.assertEqual(manifest["header_bytes"], MF.HEADER_BYTES)
        self.assertEqual(len((self.backup / "header.bin").read_bytes()), MF.HEADER_BYTES)
        self.assertNotIn("header.bin", [r["file"] for r in manifest["tensors"]])

    def test_two_tensors_with_the_same_name_in_the_backup_do_not_collide(self):
        """Two tensors whose names would sanitize to the same spelling get their own files."""
        tensors = dict(TENSORS)
        tensors["blk.0.a/b.weight"] = ("BF16", [2, 2], 7)
        pack = build_pack(self.t / "collide.basalt", tensors=tensors)
        T.transpose(str(pack), r".*weight", str(self.backup))
        manifest = _manifest(self.backup)
        files = [r["file"] for r in manifest["tensors"]]
        self.assertEqual(len(files), len(set(files)))
        for rec in manifest["tensors"]:
            self.assertEqual((self.backup / rec["file"]).read_bytes(), stored_bytes(rec["name"], tensors), rec["name"])

    def test_the_backup_is_read_back_before_the_pack_is_written(self):
        """A backup that cannot be read back is not a backup: the pack is not written."""
        real = T._verify_backup

        def failing(dirfd, manifest):
            raise OSError("the backup is not readable")

        T._verify_backup = failing
        try:
            with self.assertRaises(ValueError) as c:
                T.transpose(str(self.pack), UPCALL, str(self.backup))
            self.assertIn("the pack was not changed", str(c.exception))
            self.assertIn(str(self.backup), str(c.exception))
        finally:
            T._verify_backup = real
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_printed_undo_command_quotes_its_paths(self):
        """A path with a space or a shell character must survive being pasted as printed."""
        pack = self.t / "my pack.basalt"
        build_pack(pack)
        backup = self.t / "my backup"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(pack), UPCALL, str(backup))
        command = [line for line in out.getvalue().splitlines() if line.startswith("to undo:")][-1]
        argv = shlex.split(command.split("to undo: ", 1)[1])
        self.assertIn(str(pack), argv)
        self.assertIn(str(backup), argv)

    def test_the_undo_refuses_a_meta_changed_after_the_transpose(self):
        """A meta edited after the transpose is a change the undo must not overwrite."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        m = MF.ModelFile(str(self.pack))
        off, size = m.section("meta")
        with open(self.pack, "r+b") as f:
            f.seek(off)
            f.write(b"X" * size)
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("changed after the transpose", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_undo_refuses_a_header_without_meta(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        with open(self.pack, "r+b") as f:
            header = f.read(MF.HEADER_BYTES)
            _, version, count, size, part, extra, _, pack_id = MF.HEADER.unpack_from(header)
            sections = []
            for i in range(count):
                entry = MF.ENTRY.unpack_from(header, MF.HEADER.size + i * MF.ENTRY.size)
                name, offset, length, digest, section_part, _ = entry
                name = name.rstrip(b"\0").decode()
                if name != "meta":
                    sections.append((name, section_part, offset, length, digest))
            f.seek(0)
            f.write(MF.build_header(part, extra, pack_id, size, sections, version=version))
        before = self.pack.read_bytes()
        with self.assertRaisesRegex(ValueError, "different header"):
            T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_restores_the_meta_as_well(self):
        """The undo puts every byte back: the meta's bytes come from the backup."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)
        self.assertTrue(MF.ModelFile(str(self.pack)).verify("meta"))

    def test_a_partial_backup_names_the_directory_to_remove(self):
        """A backup that fails while it is written leaves a half-made directory: the refusal names it."""
        real = T._write_backup_file

        def failing(dirfd, name, data):
            raise OSError("no space left on device")

        T._write_backup_file = failing
        try:
            with self.assertRaises(ValueError) as c:
                T.transpose(str(self.pack), UPCALL, str(self.backup))
        finally:
            T._write_backup_file = real
        message = str(c.exception)
        self.assertIn(str(self.backup), message)
        self.assertIn("remove", message)
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_refusal_for_a_changed_pack_says_what_to_do(self):
        """A pack that was changed after the transpose cannot be undone: the refusal says what to do instead."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        _change_a_tensor(self.pack, "blk.0.ffn_up_shexp.weight")
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        message = str(c.exception)
        self.assertIn("changed after the transpose", message)
        self.assertIn("restore a clean copy", message)
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_refuses_a_pack_this_backup_did_not_make(self):
        """Two packs of the same layout: the undo must not write the other's bytes into one."""
        other = build_pack(self.t / "other.basalt",
                           tensors={"blk.0.ffn_up_shexp.weight": ("BF16", [3, 5], 21)})
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        before = other.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(other), str(self.backup))
        self.assertIn("does not belong", str(c.exception))
        self.assertEqual(other.read_bytes(), before)

    def test_the_undo_refuses_a_pack_changed_after_the_transpose(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        _change_a_tensor(self.pack, "blk.0.ffn_up_shexp.weight")
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("changed after the transpose", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_refuses_a_backup_whose_record_leaves_the_pack(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        manifest = _manifest(self.backup)
        manifest["tensors"][0]["bytes"] = manifest["pack_bytes"]
        _write_manifest(self.backup, manifest)
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("outside the pack", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_refuses_a_backup_with_overlapping_ranges(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        manifest = _manifest(self.backup)
        manifest["tensors"][1]["offset"] = manifest["tensors"][0]["offset"]
        _write_manifest(self.backup, manifest)
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("overlap", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_refuses_a_backup_file_that_is_not_in_the_backup(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        manifest = _manifest(self.backup)
        manifest["tensors"][0]["file"] = "../elsewhere.bin"
        _write_manifest(self.backup, manifest)
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("not the name of a file in the backup", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_refuses_a_backup_whose_bytes_do_not_match_its_manifest(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        broken = self.backup / "tensor-0000.bin"
        broken.write_bytes(b"\0" * broken.stat().st_size)
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("manifest", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_refuses_a_backup_whose_meta_disagrees_with_its_records(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        manifest = _manifest(self.backup)
        manifest["tensors"][0]["shape"] = [5, 3]
        _write_manifest(self.backup, manifest)
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("disagrees", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_undo_refuses_manifest_with_a_different_meta_range(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        manifest = _manifest(self.backup)
        manifest["sections"]["meta"] = manifest["sections"]["gguf"]
        _write_manifest(self.backup, manifest)
        before = self.pack.read_bytes()
        with self.assertRaisesRegex(ValueError, "section"):
            T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_undo_refuses_changed_unselected_bytes(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        _change_a_tensor(self.pack, "output.weight")
        before = self.pack.read_bytes()
        with self.assertRaisesRegex(ValueError, "changed after the transpose"):
            T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_undo_says_when_the_pack_was_never_transposed(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        T.undo(str(self.pack), str(self.backup))
        out = _captured_stdout()
        with out:
            T.undo(str(self.pack), str(self.backup))
        self.assertIn("nothing to undo", out.text())

    def test_the_undo_refuses_a_directory_that_is_not_a_backup(self):
        empty = self.t / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(empty))
        self.assertIn("not a backup directory", str(c.exception))

    def test_the_undo_refuses_a_backup_that_does_not_exist(self):
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(self.t / "no-such-dir"))
        self.assertIn("does not exist", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_undo_refuses_a_dry_run(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        after = self.pack.read_bytes()
        with self.assertRaises(SystemExit):
            T.main([str(self.pack), "--undo", str(self.backup), "--dry-run"])
        self.assertEqual(self.pack.read_bytes(), after)


class _captured_stdout:
    """The text a block of code prints."""

    def __init__(self):
        self.buffer = None
        self.saved = None

    def __enter__(self):
        import contextlib
        import io
        self.buffer = io.StringIO()
        self.ctx = contextlib.redirect_stdout(self.buffer)
        self.ctx.__enter__()
        return self

    def __exit__(self, *args):
        return self.ctx.__exit__(*args)

    def text(self):
        return self.buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
