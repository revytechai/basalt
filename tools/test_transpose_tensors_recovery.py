"""Tests for the recovery and the boundaries of tools/transpose_tensors.py: a run that is interrupted, a pack whose
header was torn, the lock that keeps two runs apart, the memory the undo takes, and the line between a run that
changed the pack and a run that did not.

    python3 -m unittest tools.test_transpose_tensors_recovery
"""
from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from transpose_tensors_fixtures import META_PADDING, TENSORS, UPCALL, build_pack, rewrite_meta, set_file_bytes

MF = import_module("model_file")
T = import_module("transpose_tensors")


class Recovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = build_pack(self.t / "tiny.basalt")
        self.before = self.pack.read_bytes()
        self.backup = self.t / "backup"

    def tearDown(self):
        self.tmp.cleanup()

    def test_invalid_tensor_dimensions_and_ranges_fail_before_backup(self):
        for field, value in (("shape", 3), ("offset", 0.5), ("offset", True), ("bytes", 30.5)):
            with self.subTest(field=field, value=value):
                build_pack(self.pack, meta_padding=META_PADDING)
                meta = json.loads(MF.ModelFile(str(self.pack)).read("meta"))
                meta["tensors"]["blk.0.ffn_up_shexp.weight"][field] = value
                rewrite_meta(self.pack, meta)
                before = self.pack.read_bytes()
                backup = self.t / f"{field}-{value}"
                with self.assertRaisesRegex(ValueError, "nothing was changed"):
                    T.transpose(str(self.pack), UPCALL, str(backup))
                self.assertFalse(backup.exists())
                self.assertEqual(self.pack.read_bytes(), before)

    def test_selection_cannot_change_an_unselected_tensor(self):
        meta = json.loads(MF.ModelFile(str(self.pack)).read("meta"))
        tensors = meta["tensors"]
        tensors["blk.0.ffn_up_shexp.weight"]["offset"] = tensors["blk.0.ffn_gate_inp.weight"]["offset"] + 2
        rewrite_meta(self.pack, meta)
        before = self.pack.read_bytes()
        with self.assertRaisesRegex(ValueError, "same bytes"):
            T.transpose(str(self.pack), UPCALL, str(self.backup))
        self.assertFalse(self.backup.exists())
        self.assertEqual(self.pack.read_bytes(), before)

    def test_unselected_matrix_can_omit_its_redundant_byte_count(self):
        meta = json.loads(MF.ModelFile(str(self.pack)).read("meta"))
        del meta["tensors"]["output.weight"]["bytes"]
        rewrite_meta(self.pack, meta)
        before = self.pack.read_bytes()
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_invalid_tensor_entries_fail_before_backup(self):
        for value in (None, {"section": [], "type": "BF16", "shape": [1, 1]}, {"type": []}):
            with self.subTest(value=value):
                meta = json.loads(MF.ModelFile(str(self.pack)).read("meta"))
                meta["tensors"]["blk.0.ffn_up_shexp.weight"] = value
                rewrite_meta(self.pack, meta)
                before = self.pack.read_bytes()
                with self.assertRaisesRegex(ValueError, "nothing was changed"):
                    T.transpose(str(self.pack), UPCALL, str(self.backup))
                self.assertFalse(self.backup.exists())
                self.assertEqual(self.pack.read_bytes(), before)

    def test_malformed_backup_identifiers_are_refused(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        patched = self.pack.read_bytes()
        path = self.backup / T.MANIFEST_NAME
        saved = path.read_text()
        for field in ("name", "file"):
            with self.subTest(field=field):
                manifest = json.loads(saved)
                manifest["tensors"][-1][field] = ["invalid"]
                path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "nothing was changed"):
                    T.undo(str(self.pack), str(self.backup))
                self.assertEqual(self.pack.read_bytes(), patched)

    def test_backup_manifest_must_survive_readback(self):
        write = T._write_manifest

        def damaged(dirfd, manifest):
            write(dirfd, dict(manifest, tensors=[]))

        with patch.object(T, "_write_manifest", damaged):
            with self.assertRaisesRegex(ValueError, "manifest"):
                T.transpose(str(self.pack), UPCALL, str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_undo_rejects_numeric_lookalikes_before_any_restore(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        patched = self.pack.read_bytes()
        path = self.backup / T.MANIFEST_NAME
        saved = path.read_text()
        for field in ("offset", "bytes", "shape"):
            with self.subTest(field=field):
                manifest = json.loads(saved)
                rec = manifest["tensors"][-1]
                rec[field] = list(map(float, rec[field])) if field == "shape" else float(rec[field])
                path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    T.undo(str(self.pack), str(self.backup))
                self.assertEqual(self.pack.read_bytes(), patched)

    def test_undo_uses_the_verified_tensor_after_path_replacement(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        tensor = self.backup / (T.TENSOR_FILE % 0)
        restore = T._restore_tensor

        def replaced(fd, dirfd, rec):
            if rec["file"] == tensor.name:
                tensor.rename(self.t / "saved")
                tensor.write_bytes(bytes(rec["bytes"]))
            restore(fd, dirfd, rec)

        with patch.object(T, "_restore_tensor", replaced):
            T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_undo_refuses_a_backup_linked_to_an_outside_file(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        patched = self.pack.read_bytes()
        os.link(self.backup / (T.TENSOR_FILE % 0), self.t / "outside")
        with self.assertRaisesRegex(ValueError, "backup"):
            T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), patched)

    def test_unwritable_backup_parent_leaves_pack_alone(self):
        with patch.object(os, "mkdir", side_effect=PermissionError("read-only parent")):
            with self.assertRaisesRegex(PermissionError, "read-only parent"):
                T.transpose(str(self.pack), UPCALL, str(self.backup))
        self.assertFalse(self.backup.exists())
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_bad_regex_leaves_no_backup(self):
        with self.assertRaisesRegex(ValueError, "regular expression"):
            T.transpose(str(self.pack), "[", str(self.backup))
        self.assertFalse(self.backup.exists())
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_retry_after_torn_header_and_failed_rollback(self):
        write = T._write_at

        def interrupted(fd, off, data):
            if off == 0 and os.fstat(fd).st_ino == self.pack.stat().st_ino:
                changed = [i for i, value in enumerate(data) if value != self.before[i]]
                write(fd, off, data[:changed[len(changed) // 2]])
                raise OSError("header interrupted")
            write(fd, off, data)

        with patch.object(T, "_write_at", interrupted), patch.object(T, "_restore", side_effect=OSError("rollback")):
            with self.assertRaisesRegex(OSError, "header interrupted") as error:
                T.transpose(str(self.pack), UPCALL, str(self.backup))
        self.assertIn("NOT restored", str(error.exception.__notes__))
        self.assertNotEqual(self.pack.read_bytes()[:MF.HEADER_BYTES], self.before[:MF.HEADER_BYTES])
        T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_broken_pipe_after_commit_does_not_fail_at_interpreter_exit(self):
        code = """
import os, sys
import transpose_tensors as tool
outcome = tool._outcome
def disconnect(*args):
    reader, writer = os.pipe()
    os.close(reader)
    os.dup2(writer, sys.stdout.fileno())
    os.close(writer)
    outcome(*args)
tool._outcome = disconnect
sys.exit(tool.main())
"""
        run = subprocess.run([sys.executable, "-c", code, str(self.pack), "--match", UPCALL,
                              "--backup", str(self.backup)], cwd=HERE, capture_output=True, text=True)
        self.assertIn("was patched anyway", run.stderr)
        self.assertEqual(run.returncode, 0, run.stderr)
        T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_undo_restores_a_pack_whose_header_was_torn(self):
        """An interrupted header write can contain bytes from both versions."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        before = self.before[:MF.HEADER_BYTES]
        after = self.pack.read_bytes()[:MF.HEADER_BYTES]
        changes = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        cut = changes[len(changes) // 2]
        torn = before[:cut] + after[cut:]
        self.assertNotIn(torn, (before, after))
        with open(self.pack, "r+b") as f:
            f.write(torn)
        T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_a_failed_transpose_leaves_the_pack_as_it_was(self):
        """A write that fails in the middle: the pack is restored from the backup it took."""
        real = T.write_at
        calls = []

        def failing(fd, off, data):
            calls.append(off)
            if len(calls) == 2:
                raise OSError("no space left on device")
            return real(fd, off, data)

        T.write_at = failing
        try:
            with self.assertRaises(OSError):
                T.transpose(str(self.pack), UPCALL, str(self.backup))
        finally:
            T.write_at = real
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_an_interrupted_undo_can_be_run_again(self):
        """An undo that fails in the middle leaves a mixed pack; running it again restores it."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        patched = self.pack.read_bytes()
        real = T._restore_tensor
        calls = []

        def failing(fd, dirfd, rec):
            calls.append(rec["name"])
            if len(calls) == 2:
                raise OSError("no space left on device")
            return real(fd, dirfd, rec)

        T._restore_tensor = failing
        try:
            with self.assertRaises(OSError):
                T.undo(str(self.pack), str(self.backup))
        finally:
            T._restore_tensor = real
        self.assertNotEqual(self.pack.read_bytes(), patched)
        T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_retry_after_undo_writes_part_of_a_tensor(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        patched = self.pack.read_bytes()
        real_write = os.write
        pack_fd = None

        def interrupted_write(fd, data):
            nonlocal pack_fd
            if os.fstat(fd).st_ino != self.pack.stat().st_ino:
                return real_write(fd, data)
            if pack_fd is None:
                pack_fd = fd
                return real_write(fd, data[:len(data) // 2])
            raise OSError("interrupted inside a tensor")

        with patch.object(os, "write", interrupted_write):
            with self.assertRaisesRegex(OSError, "interrupted inside a tensor"):
                T.undo(str(self.pack), str(self.backup))
        self.assertNotEqual(self.pack.read_bytes(), patched)
        self.assertNotEqual(self.pack.read_bytes(), self.before)
        T.undo(str(self.pack), str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_rollback_uses_the_backup_opened_before_the_patch(self):
        original = self.t / "original-backup"

        def interrupted_write(fd, offset, data):
            T._write_at(fd, offset, data[:len(data) // 2])
            self.backup.rename(original)
            self.backup.mkdir()
            raise OSError("interrupted after backup moved")

        with patch.object(T, "write_at", interrupted_write):
            with self.assertRaisesRegex(OSError, "interrupted after backup moved"):
                T.transpose(str(self.pack), UPCALL, str(self.backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_pack_is_locked_while_it_is_patched(self):
        """Two runs cannot patch the same pack at once: the second is refused."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        patched = self.pack.read_bytes()
        fd = os.open(str(self.pack), os.O_RDWR)
        try:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (ImportError, OSError):
            os.close(fd)
            self.skipTest("this host cannot take the lock the tool takes")
        try:
            with self.assertRaises(ValueError) as c:
                T.transpose(str(self.pack), UPCALL, str(self.t / "second"))
            self.assertIn("another run", str(c.exception))
        finally:
            os.close(fd)
        self.assertEqual(self.pack.read_bytes(), patched)

    def test_the_undo_reads_the_backup_in_chunks(self):
        """The undo moves the bytes in chunks: it never holds a whole tensor."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        reads = []
        real = os.read

        def counting(fd, size):
            reads.append(size)
            return real(fd, size)

        with patch.object(os, "read", counting), patch.object(T, "CHECK_ELEMENTS", 2):
            T.undo(str(self.pack), str(self.backup))
        self.assertTrue(reads)
        self.assertLessEqual(max(reads), T.CHUNK)
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_a_closed_pipe_leaves_the_pack_unchanged(self):
        """The line the tool prints before it writes the pack is flushed: a reader that closed the pipe stops the
        run before the pack changes."""
        proc = subprocess.Popen([sys.executable, str(HERE / "transpose_tensors.py"), str(self.pack),
                                 "--match", UPCALL, "--backup", str(self.backup)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        proc.stdout.close()
        proc.wait(timeout=120)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_output_failure_is_reported_on_stderr(self):
        class Failing:
            """A stdout that fails on its third line: the tool's outcome lines come after the patch."""

            def __init__(self):
                self.writes = 0

            def write(self, text):
                self.writes += 1
                if self.writes >= 5:
                    raise BrokenPipeError(errno.EPIPE, "Broken pipe")
                return len(text)

            def flush(self):
                pass

        saved = sys.stdout
        sys.stdout = Failing()
        stderr = io.StringIO()
        try:
            with contextlib.redirect_stderr(stderr):
                T.transpose(str(self.pack), UPCALL, str(self.backup))
        finally:
            sys.stdout = saved
        self.assertIn("the output failed", stderr.getvalue())
        self.assertIn("was patched anyway", stderr.getvalue())
        self.assertNotEqual(self.pack.read_bytes(), self.before)

    def test_the_backup_is_complete_after_a_run(self):
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        manifest = json.loads((self.backup / "manifest.json").read_text())
        self.assertEqual(manifest["version"], 2)
        self.assertEqual(manifest["header_bytes"], MF.HEADER_BYTES)
        self.assertIn("header_after_sha256", manifest)
        self.assertNotEqual(manifest["header_sha256"], manifest["header_after_sha256"])

    def test_a_pack_that_ends_inside_a_tensor_is_refused(self):
        pack = build_pack(self.t / "short.basalt", meta_first=True)
        m = MF.ModelFile(str(pack))
        entry = json.loads(m.read("meta"))["tensors"]["blk.1.ffn_up_shexp.weight"]
        gguf_off, _size = m.section("gguf")
        cut = gguf_off + entry["offset"] + entry["bytes"] // 2
        self.assertGreater(cut, gguf_off + entry["offset"])         # the cut is inside the tensor
        self.assertLess(cut, gguf_off + entry["offset"] + entry["bytes"])
        with open(pack, "r+b") as f:
            f.truncate(cut)
        set_file_bytes(pack, cut)
        before = pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), UPCALL, str(self.backup))
        self.assertIn("outside the pack", str(c.exception))
        self.assertIn("nothing was changed", str(c.exception))
        self.assertEqual(pack.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
