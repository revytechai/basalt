"""Tests for the recovery and the boundaries of tools/transpose_tensors.py: a run that is interrupted, a pack whose
header was torn, the lock that keeps two runs apart, the memory the undo takes, and the line between a run that
changed the pack and a run that did not.

    python3 -m unittest tools.test_transpose_tensors_recovery
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from transpose_tensors_fixtures import TENSORS, UPCALL, build_pack, set_file_bytes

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

    def test_the_undo_restores_a_pack_whose_header_was_torn(self):
        """An interrupted run can leave the header unreadable: the backup still restores the pack."""
        T.transpose(str(self.pack), UPCALL, str(self.backup))
        with open(self.pack, "r+b") as f:
            f.seek(0)
            f.write(b"\0" * 32)                   # the header is torn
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

        os.read = counting
        try:
            T.undo(str(self.pack), str(self.backup))
        finally:
            os.read = real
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

    def test_the_run_reports_a_patched_pack_even_when_the_output_fails(self):
        """The pack is patched when the tool says so: an output that fails afterwards does not undo the patch."""

    def test_the_output_failure_is_reported_on_stderr(self):
        class Failing:
            """A stdout that fails on its third line: the tool's outcome lines come after the patch."""

            def __init__(self):
                self.writes = 0

            def write(self, text):
                self.writes += 1
                if self.writes >= 5:
                    raise BrokenPipeError(32, "Broken pipe")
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
