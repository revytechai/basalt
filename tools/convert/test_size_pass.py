"""Tests for the converter's size pass (tools/convert/size_pass.py and the writer in tools/model_file.py): the writer
refuses a section one part cannot hold before it reads a byte of that section, the size-only writer records the
sections' sizes and writes no file, and --dry-run with a --checkpoint prints the plan, writes nothing and refuses a
section that does not fit.

    python3 -m unittest discover -s tools/convert -p 'test_size_pass.py'"""
from __future__ import annotations

import contextlib
import io
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import model_file as M  # noqa: E402
import model_sections as S  # noqa: E402
import size_pass  # noqa: E402
from model_file import ModelWriter, Stream  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

SIZE = 1_000_000


def unread():
    """A chunk generator that fails when it is read: the section must be refused before it is."""
    raise AssertionError("the section was read")
    yield b""          # a generator: the body runs when it is iterated


class WriterRefusal(unittest.TestCase):
    """The writer refuses a section one part cannot hold before it consumes any of that section's bytes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        ModelWriter.section_limit = M.part_bytes_for(SIZE)

    def tearDown(self):
        ModelWriter.section_limit = None
        self.tmp.cleanup()

    def test_add_parts_refuses_before_the_stream_is_read(self):
        w = ModelWriter(str(self.dir / "p.basalt"))
        parts = [Stream(SIZE + 1, unread())]
        with self.assertRaises(ValueError) as e:
            w.add_parts("experts", parts, M.TENSOR_ALIGN)
        self.assertIn("section experts", str(e.exception))
        self.assertIn("--max-part-gb", str(e.exception))
        self.assertEqual(w.entries, [])

    def test_add_chunks_stops_a_stream_longer_than_declared(self):
        w = ModelWriter(str(self.dir / "long.basalt"))
        chunks = iter([b"x" * 6, b"y" * 6])
        with self.assertRaises(IOError):
            w.add_chunks("dense", chunks, 10)
        w.f.close()
        self.assertNotIn(b"y", (self.dir / "long.basalt").read_bytes())   # the extra bytes were never written

    def test_add_parts_stops_a_stream_part_longer_than_declared(self):
        w = ModelWriter(str(self.dir / "longp.basalt"))
        parts = [Stream(4, iter([b"abcdefgh"]))]
        with self.assertRaises(IOError):
            w.add_parts("experts", parts, M.TENSOR_ALIGN)
        w.f.close()

    def test_add_chunks_refuses_before_the_stream_is_read(self):
        w = ModelWriter(str(self.dir / "c.basalt"))
        chunks = unread()
        with self.assertRaises(ValueError) as e:
            w.add_chunks("experts", chunks, SIZE + 1)
        self.assertIn("section experts", str(e.exception))
        self.assertEqual(w.entries, [])

    def test_add_bytes_refuses_before_the_bytes_are_written(self):
        w = ModelWriter(str(self.dir / "b.basalt"))
        with self.assertRaises(ValueError):
            w.add_bytes("meta", b"x" * (SIZE + 1))
        self.assertEqual(w.entries, [])
        self.assertEqual(w.f.tell(), M.HEADER_BYTES)      # only the header was written

    def test_exact_fit_passes_and_one_byte_more_is_refused(self):
        w = ModelWriter(str(self.dir / "f.basalt"))
        w.add_bytes("meta", b"x" * SIZE)                   # exactly one part
        self.assertEqual(w.entries[-1][2], SIZE)
        with self.assertRaises(ValueError) as e:
            w.add_bytes("meta2", b"x" * (SIZE + 1))         # one byte more
        self.assertIn("section meta2", str(e.exception))
        self.assertIn(f"{SIZE + 1} bytes", str(e.exception))

    def test_the_refusal_names_the_limit_that_would_hold_it(self):
        msg = size_pass.check_part_limit([("experts", SIZE + 1)], M.part_bytes_for(SIZE))
        self.assertIn("section experts", msg)
        self.assertIn("--max-part-gb", msg)
        self.assertIn("before writing", msg)


class SizePassState(unittest.TestCase):
    """The size pass is an object the caller owns, not a module global: two passes in one process keep their own
    plan, and a real write after them is a real write."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_model_sections_has_no_size_pass_globals(self):
        for name in ("PLAN_ONLY", "LAST_WRITER"):
            self.assertFalse(hasattr(S, name), f"model_sections.{name} is a module global again")

    def test_two_size_passes_keep_their_own_sizes(self):
        one = size_pass.SizePass(limit=1 << 30)
        two = size_pass.SizePass(limit=1 << 30)
        p1, w1 = S.stage_pack(self.dir / "one.basalt", one)
        w1.add_bytes("meta", b"x" * 10)
        p2, w2 = S.stage_pack(self.dir / "two.basalt", two)
        w2.add_bytes("meta", b"y" * 20)
        self.assertEqual(one.sizes, [("meta", 10)])
        self.assertEqual(two.sizes, [("meta", 20)])
        self.assertIs(one.writer, w1)
        self.assertIs(two.writer, w2)
        self.assertFalse(p1.exists() or p2.exists())       # a size pass writes no file

    def test_a_size_pass_leaves_a_following_real_write_alone(self):
        one = size_pass.SizePass(limit=1 << 30)
        partial, w = S.stage_pack(self.dir / "plan.basalt", one)
        w.add_bytes("meta", b"x" * 10)
        out = self.dir / "real.basalt"
        partial, w = S.stage_pack(out)
        self.assertFalse(w.sizes_only)                     # a real write, not a size pass
        w.add_bytes("meta", b"y" * 20)
        w.close()
        S.publish_pack(partial, out, force=False)
        self.assertTrue(out.exists())
        self.assertEqual(M.ModelFile(str(out)).read("meta"), b"y" * 20)

    def test_a_size_pass_publishes_nothing(self):
        one = size_pass.SizePass(limit=1 << 30)
        out = self.dir / "x.basalt"
        partial, w = S.stage_pack(out, one)
        w.add_bytes("meta", b"x" * 10)
        S.publish_pack(partial, out, force=False, size_pass=one)
        self.assertFalse(out.exists())


class SizeOnlyWriter(unittest.TestCase):
    """The size-only writer: the sections' sizes are recorded and nothing is written."""

    def test_it_records_the_sizes_and_writes_no_file(self):
        w = ModelWriter(sizes_only=True)
        w.add_bytes("meta", b"abc")
        w.add_parts("gguf", [Stream(10, unread()), b"xy"], M.TENSOR_ALIGN)
        self.assertEqual(w.sizes, [("meta", 3), ("gguf", 4098)])
        self.assertEqual([n for n, _, _, _ in w.entries], ["meta", "gguf"])
        self.assertIsNone(w.path)

    def test_a_section_of_an_unknown_size_is_noted(self):
        """A size pass cannot know a section's size without reading the weights: it says so instead of guessing."""
        w = ModelWriter(sizes_only=True)
        self.assertEqual(w.add_chunks("experts", unread()), 0)
        self.assertEqual(w.sizes, [])
        self.assertEqual(w.unknown, ["experts"])


class EmptyPlan(unittest.TestCase):
    def test_a_pass_that_records_no_section_is_refused_not_fit(self):
        sp = size_pass.SizePass(10 ** 12)
        self.assertIn("no sections recorded", sp.refusal() or "")
        self.assertIn("--checkpoint", sp.refusal() or "")
        sp.record(ModelWriter(sizes_only=True))
        self.assertIn("no sections recorded", sp.refusal() or "")

    def test_a_pass_with_only_unknown_sizes_is_not_refused_as_empty(self):
        sp = size_pass.SizePass(10 ** 12)
        w = ModelWriter(sizes_only=True)
        sp.record(w)
        w.add_chunks("dense", iter([]))
        self.assertEqual((list(sp.sizes), list(sp.unknown)), ([], ["dense"]))
        self.assertFalse(sp.empty())
        self.assertIsNone(sp.refusal())


class DoneLine(unittest.TestCase):
    def test_a_converter_that_counts_its_own_sections_shares_the_done_line(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "x.basalt"
            out.write_bytes(b"\0" * 1024)
            self.assertEqual(S.sections_done_line(3, out, object()), "done: 3 sections planned (a size pass writes no pack)")
            self.assertEqual(S.sections_done_line(3, out), f"done: 3 sections, 0.000 GiB -> {out}")
            self.assertEqual(S.sections_done_line(3, out, None, 2.0), f"done: 3 sections, 0.000 GiB, 2.0 s -> {out}")


@needs_regex
class RealConversionRefusal(unittest.TestCase):
    def test_an_oversized_section_is_a_normal_error_not_a_traceback(self):
        import numpy as np
        import test_checkpoint_ernie55
        import test_checkpoint_qwen35
        families = {"qwen35": test_checkpoint_qwen35.Fixture,
                    "ernie55": lambda ck: test_checkpoint_ernie55.make_mini_checkpoint(ck, np.random.default_rng(0))}
        for family, make in families.items():
            with self.subTest(family=family), tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                ck = root / "ck"
                ck.mkdir()
                make(ck)
                out = root / "x.basalt"
                proc = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out",
                                       str(out), "--workers", "2", "--max-part-gb", "0.001"],
                                      capture_output=True, text=True)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)
                self.assertTrue(proc.stderr.startswith("convert: section "), proc.stderr)
                self.assertIn("more than one part of --max-part-gb 0.001 may hold", proc.stderr)
                self.assertFalse(out.exists())
                self.assertEqual([f.name for f in root.iterdir() if f.name.endswith(".partial")], [])


@needs_regex
class DryRunCheckpoint(unittest.TestCase):
    """--dry-run with a --checkpoint: the plan is printed, nothing is written, and a section that does not fit a
    part is refused."""

    def dry_run(self, ck: pathlib.Path, out: pathlib.Path, extra=()):
        return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out", str(out),
                               "--dry-run", "--workers", "2", *extra], capture_output=True, text=True)

    def test_a_non_ergo_checkpoint_is_planned_and_refused(self):
        from test_checkpoint_qwen35 import Fixture
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ck = root / "ck"
            ck.mkdir()
            Fixture(ck)
            out = root / "x.basalt"
            proc = self.dry_run(ck, out, ("--max-part-gb", "0.001"))
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn("size plan: gguf", proc.stdout)
            self.assertIn("section ", proc.stderr)
            self.assertIn("more than one part of --max-part-gb 0.001 may hold", proc.stderr)
            self.assertFalse(out.exists())
            self.assertEqual([p.name for p in root.iterdir() if p.name.startswith(".")], [])

    def test_a_plan_that_fits_is_printed_and_writes_nothing(self):
        from test_checkpoint_qwen35 import Fixture
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ck = root / "ck"
            ck.mkdir()
            Fixture(ck)
            out = root / "x.basalt"
            proc = self.dry_run(ck, out, ("--max-part-gb", "300"))
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertIn("size plan: gguf", proc.stdout)
            self.assertIn("fit --max-part-gb 300", proc.stdout)
            self.assertFalse(out.exists())

    def test_a_qwen4_checkpoint_is_planned_too(self):
        """--dry-run works for every --checkpoint family: the Qwen4 one plans its sections and writes nothing."""
        import json
        import qwen4moe_spec as Q
        from test_checkpoint_qwen4moe import build, tokenizer_files
        fix = json.loads((HERE / "testdata" / "qwen4moe_tiny.json").read_text())
        spec = Q.Spec.from_text_config(fix["base"]["config"])
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ck = root / "ck"
            ck.mkdir()
            build(ck)
            tokenizer_files(ck, spec.vocab)
            out = root / "x.basalt"
            proc = self.dry_run(ck, out, ("--max-part-gb", "300"))
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertIn("size plan: experts", proc.stdout)
            self.assertIn("not checked: dense, hc8", proc.stdout)   # sized only by reading: no fit verdict
            self.assertFalse(out.exists())


class PlanReport(unittest.TestCase):
    def test_a_failed_pass_gives_no_fit_verdict(self):
        import convert
        sp_args = types.SimpleNamespace(out=str(pathlib.Path(tempfile.gettempdir()) / "never.basalt"),
                                        part_limit_bytes=10 ** 12, force=False)

        def build(sp):
            raise S.ConvertError("bad config")

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            convert.plan_only(build, sp_args, lambda m: (_ for _ in ()).throw(SystemExit(m)))
        self.assertIn("size plan incomplete: bad config", str(e.exception.code))
        self.assertNotIn(" fit ", out.getvalue())

    def test_a_clean_pass_that_records_nothing_is_refused(self):
        import convert
        sp_args = types.SimpleNamespace(out=str(pathlib.Path(tempfile.gettempdir()) / "never.basalt"),
                                        part_limit_bytes=10 ** 12, force=False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            convert.plan_only(lambda sp: None, sp_args, lambda m: (_ for _ in ()).throw(SystemExit(m)))
        self.assertIn("no sections recorded", str(e.exception.code))
        self.assertNotIn(" fit ", out.getvalue())

    def test_no_fit_verdict_while_a_size_is_unknown(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            size_pass.print_size_plan([("experts", 10)], 100, None, ["dense"])
        self.assertIn("not checked: dense", out.getvalue())
        self.assertNotIn(" fit ", out.getvalue())


if __name__ == "__main__":
    unittest.main()
