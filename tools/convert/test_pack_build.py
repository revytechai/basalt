"""Tests for tools/convert/pack_build.py: staging, publish and cleanup shared by checkpoint converters."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import model_sections as S  # noqa: E402
import pack_build as P  # noqa: E402


class _Tensor:
    """A tensor the way a converter's plan holds it: a type name, a type id, a shape and its byte count."""

    def __init__(self, type_name, type_id, ne):
        self.type_name, self.type_id, self.ne = type_name, type_id, ne

    def expected_bytes(self) -> int:
        return 4 * self.ne[0]


class TensorEntriesTest(unittest.TestCase):
    """pack_build.tensor_entries: the meta's tensor table, one entry per name, in name order."""

    def test_one_entry_per_name_in_name_order(self):
        tensors = {"blk.0.a": _Tensor("BF16", 30, [4, 8]), "blk.0.b": _Tensor("F32", 0, [3])}
        got = P.tensor_entries(tensors, ["blk.0.b", "blk.0.a"], [0, 64])
        self.assertEqual(list(got), ["blk.0.b", "blk.0.a"])
        self.assertEqual(got["blk.0.b"], {"type": "F32", "type_id": 0, "shape": [3], "bytes": 12, "offset": 0})
        self.assertEqual(got["blk.0.a"], {"type": "BF16", "type_id": 30, "shape": [4, 8], "bytes": 16, "offset": 64})

    def test_shape_is_the_tensor_shape_as_ints(self):
        class _Shaped(_Tensor):
            def __init__(self):
                super().__init__("F32", 0, [2.0, 3.0])

        got = P.tensor_entries({"t": _Shaped()}, ["t"], [8])
        self.assertEqual(got["t"]["shape"], [2, 3])

    def test_a_missing_name_is_refused(self):
        with self.assertRaises(KeyError):
            P.tensor_entries({}, ["nope"], [0])


class SourceRecordsTest(unittest.TestCase):
    """pack_build.source_records: the meta's source list, one record per file, in file order."""

    def test_one_record_per_file_in_file_order(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.safetensors", Path(d) / "b.json"
            a.write_bytes(b"abc")
            b.write_bytes(b"")
            got = P.source_records([a, b], lambda p: "fp-" + p.name)
        self.assertEqual(got, [
            {"path": "a.safetensors", "size": 3, "fingerprint_sha256_first_last_64mib_and_size": "fp-a.safetensors"},
            {"path": "b.json", "size": 0, "fingerprint_sha256_first_last_64mib_and_size": "fp-b.json"},
        ])

    def test_no_files_gives_no_records(self):
        self.assertEqual(P.source_records([], lambda p: "x"), [])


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


class _Plan:
    """A plan with one streamed (Q8_0) tensor and one float tensor."""

    def __init__(self):
        self.tensors = {"q": _Tensor("Q8_0", 8, [2]), "f": _Tensor("F32", 0, [1])}

    def chunks(self, n, pool):
        def gen():
            raise AssertionError("a streamed tensor's chunks are read by the writer, not by gguf_parts")
            yield b""
        return gen()

    def float_bytes(self, n):
        return b"\x00" * self.tensors[n].expected_bytes()


class GgufPartsTest(unittest.TestCase):
    """pack_build.gguf_parts: a streamed type as a Stream of its declared size (not read), any other as its bytes."""

    def test_streamed_and_float_parts_in_plan_order(self):
        from model_file import Stream
        parts, names = P.gguf_parts(_Plan(), None)
        self.assertEqual(names, ["q", "f"])
        self.assertIsInstance(parts[0], Stream)
        self.assertEqual(parts[0].size, 8)
        self.assertEqual(parts[1], b"\x00" * 4)


class TensorEntriesRefusalTest(unittest.TestCase):
    """pack_build.tensor_entries refuses a table it cannot build exactly (no silent truncation)."""

    def test_missing_offset_extra_offset_and_duplicate_name(self):
        ts = {"a": _Tensor("F32", 0, [1]), "b": _Tensor("F32", 0, [1])}
        with self.assertRaises(ValueError):
            P.tensor_entries(ts, ["a", "b"], [0])
        with self.assertRaises(ValueError):
            P.tensor_entries(ts, ["a"], [0, 4])
        with self.assertRaises(ValueError):
            P.tensor_entries(ts, ["a", "a"], [0, 4])


class GgufPartsRuleTest(unittest.TestCase):
    """pack_build.gguf_parts with a caller's streamed rule (gemma4 streams by its source form)."""

    def test_custom_rule(self):
        from model_file import Stream
        parts, names = P.gguf_parts(_Plan(), None, streamed=lambda info: info.type_name == "F32")
        self.assertEqual(names, ["q", "f"])
        self.assertIsInstance(parts[1], Stream)
        self.assertNotIsInstance(parts[0], Stream)


class WriteExpertPayloadTest(unittest.TestCase):
    """pack_build.write_expert_payload: experts, then experts.layout; a missing experts object fails loudly."""

    def test_order_and_none(self):
        calls = []

        class _Job:
            def chunks(self, name, chunks, size=None):
                calls.append((name, size) if size is not None else name)

            def bytes(self, name, data):
                calls.append(name)

        class _Experts:
            total = 7

            def chunks(self, pool):
                return iter(())

            def layout_text(self):
                return b"layout"

        job = _Job()
        P.write_expert_payload(job, _Experts(), None)
        self.assertEqual(calls, [("experts", 7), "experts.layout"])   # the size declared up front
        with self.assertRaises(AttributeError):
            P.write_expert_payload(job, None, None)


class GgufPartsSizeTest(unittest.TestCase):
    """pack_build.gguf_parts refuses a float part whose length differs from its table entry."""

    def test_float_bytes_must_match(self):
        plan = _Plan()
        plan.float_bytes = lambda n: b"\x00" * 3
        with self.assertRaises(S.ConvertError):
            P.gguf_parts(plan, None)


class PublishFailureTest(unittest.TestCase):
    """pack_build.write_staged_pack: what is left of a finished pack that could not get its name."""

    def publish(self, folder, force):
        class _Job:
            def __init__(self, w):
                self.w = w
        with self.assertRaises(SystemExit) as stop:
            P.write_staged_pack(Path(folder) / "m.basalt", force, _Job, self.fail, lambda j: None)
        return str(stop.exception), [p.name for p in Path(folder).iterdir()]

    def test_a_failed_publish_keeps_the_finished_pack(self):
        for force in (False, True):
            with self.subTest(force=force), tempfile.TemporaryDirectory() as d, \
                    mock.patch("os.link", side_effect=OSError("no links")), mock.patch("os.replace", side_effect=OSError("rename failed")), \
                    mock.patch("os.rename", side_effect=OSError("rename failed")):
                text, left = self.publish(d, force)
                self.assertEqual(len(left), 1, left)
                self.assertTrue(text.endswith(f"the finished file is kept as {Path(d) / left[0]}"), text)

    def test_a_name_taken_meanwhile_keeps_only_the_first(self):
        with tempfile.TemporaryDirectory() as d:
            orig = S.publish_pack

            def late(partial, out, force, size_pass=None):
                out.write_bytes(b"another writer's")
                orig(partial, out, force, size_pass)

            with mock.patch.object(S, "publish_pack", late):
                text, left = self.publish(d, False)
            self.assertIn("exists (use --force to overwrite)", text)
            self.assertEqual(left, ["m.basalt"])
            self.assertEqual((Path(d) / "m.basalt").read_bytes(), b"another writer's")


if __name__ == "__main__":
    unittest.main()
