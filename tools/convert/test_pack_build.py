"""Tests for tools/convert/pack_build.py: staging, publish and cleanup shared by checkpoint converters."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import model_sections as S  # noqa: E402
import pack_build as P  # noqa: E402


class WriteStagedPackTest(unittest.TestCase):
    """pack_build.write_staged_pack / write_tokenizer_sections: the staging, publish and cleanup a checkpoint build shares."""

    class _Job:
        def __init__(self, w):
            self.w = w
            self.rows = []
            self.files = []

        def file(self, name, src):
            self.files.append((name, Path(src).read_bytes()))

        def bytes(self, name, data):
            self.w.add_bytes(name, data)
            self.rows.append((name, len(data)))

    def test_success_publishes_and_returns_job(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "m.basalt"
            job = P.write_staged_pack(out, False, self._Job, self.fail, lambda j: j.bytes("meta", b"{}"))
            self.assertTrue(out.exists())
            self.assertEqual(job.rows, [("meta", 2)])
            self.assertEqual([p.name for p in Path(d).iterdir()], ["m.basalt"])

    def test_convert_error_dies_and_removes_partial(self):
        died = []

        def body(j):
            j.bytes("meta", b"{}")
            raise S.ConvertError("boom")

        def die(msg):
            died.append(msg)
            raise SystemExit(1)

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "m.basalt"
            with self.assertRaises(SystemExit):
                P.write_staged_pack(out, False, self._Job, die, body)
            self.assertEqual(died, ["boom"])
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_other_error_propagates_and_removes_partial(self):
        def body(j):
            raise ValueError("not a ConvertError")

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "m.basalt"
            with self.assertRaises(ValueError):
                P.write_staged_pack(out, False, self._Job, self.fail, body)
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_tokenizer_sections_in_name_order(self):
        import tokenizer
        calls = []
        real = tokenizer.extract_metadata

        def fake(kv, tmp):
            calls.append(kv)
            (Path(tmp) / "tokenizer").mkdir(parents=True)
            (Path(tmp) / "tokenizer" / "b.json").write_text("B")
            (Path(tmp) / "tokenizer" / "a.json").write_text("A")
            (Path(tmp) / "tokenizer" / "sub").mkdir()

        tokenizer.extract_metadata = fake
        try:
            with tempfile.TemporaryDirectory() as d:
                job = self._Job(None)
                P.write_tokenizer_sections(job, {"k": 1}, Path(d))
        finally:
            tokenizer.extract_metadata = real
        self.assertEqual(calls, [{"k": 1}])
        self.assertEqual(job.files, [("tokenizer/a.json", b"A"), ("tokenizer/b.json", b"B")])


if __name__ == "__main__":
    unittest.main()
