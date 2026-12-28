#!/usr/bin/env python3
"""tools/pipeline_stats.py: the NVIDIA driver's base is taken off, the order, the shares beside the kernels, and the exit status."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pipeline_stats  # noqa: E402

NONE = 0x1000000000
PROFILE = """== depth 64
profile of one window of 16 rows (1749 dispatches, 64 copies); GPU time per op between timestamps:
op                                       count   GPU ms  % of step
moe_gate_up                               40.0   67.370      28.0
matvec_i8                                270.0   42.427      17.6
gone_kernel                               10.0    1.000       0.4
copy                                      71.0    0.187       0.1
GPU busy 227.9 ms of step 240.6 ms (94.7%); the GPU sat idle between its commands 4.3 ms a step
profile of 4 decode steps (positions 64 to 67), averaged a step; GPU time from timestamp queries around each dispatch:
op                                       count   GPU ms  % of step
matvec_i8                                270.0   42.427      55.5
"""


def line(kernel, local=NONE, stack=0, spec="none", extra=""):
    return ('vulkan: pipeline statistics: kernel=%s%s spec=%s executable="CS" subgroup=32 "Register Count"=51 "Binary Size"=11136 "Stack Size"=%d '
            '"Local Memory Size"=%d "Shared Memory Size"=4096' % (kernel, extra, spec, stack, local))


class PipelineStats(unittest.TestCase):
    def run_tool(self, log, profile=None):
        with tempfile.TemporaryDirectory() as d:
            args = [str(Path(d) / "log")]
            Path(args[0]).write_text("\n".join(log) + "\n", encoding="utf-8")
            if profile is not None:
                args += ["--profile", str(Path(d) / "profile")]
                Path(args[2]).write_text(profile, encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = pipeline_stats.main(args)
        return rc, out.getvalue(), err.getvalue()

    def table(self, text):
        """The cells of each kernel's row, in the order printed; the mark is a cell of its own."""
        lines = text.splitlines()
        at = next(i for i, t in enumerate(lines) if t.split()[:2] == ["kernel", "local"])
        rows = []
        for t in lines[at + 1:]:
            if t.startswith("in the profile") or " kernels to look at" in t:
                break
            rows.append(([""] if t[0] == " " else []) + t.split())
        return rows

    def test_no_local_memory_is_clean(self):
        rc, out, _ = self.run_tool(["some other line", line("scale"), line("silu", local=0)])
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.table(out), [["", "scale", "0", "0", "51", "4096", "11136", "none"], ["", "silu", "0", "0", "51", "4096", "11136", "none"]])
        self.assertIn("0 of 2 kernels to look at", out)

    def test_sorted_by_local_memory_with_the_base_taken_off(self):
        rc, out, _ = self.run_tool([line("a_small", NONE + 160), line("clean"), line("big", NONE + 512, spec="0:16,1:8"), line("stack_only", stack=64), line("plain_bytes", 300)])
        self.assertEqual(rc, 1)
        self.assertEqual([(r[0], r[1], r[2], r[3]) for r in self.table(out)],
                         [("LOOK", "big", "512", "0"), ("LOOK", "plain_bytes", "300", "0"), ("LOOK", "a_small", "160", "0"), ("LOOK", "stack_only", "0", "64"), ("", "clean", "0", "0")])
        self.assertIn("0:16,1:8", out)
        self.assertIn("4 of 5 kernels to look at", out)

    def test_shares_of_every_table_stand_beside_the_kernel(self):
        log = [line("matvec_i8", spec="0:0"), line("moe_gate_up", NONE + 160), line("unused")]
        rc, out, _ = self.run_tool(log, PROFILE)
        self.assertEqual(rc, 1)
        self.assertIn("A: percent of the step, depth 64, one window of 16 rows\n", out)
        self.assertIn("B: percent of the step, depth 64, 4 decode steps (positions 64 to 67)\n", out)
        self.assertEqual([(r[1], r[7], r[8]) for r in self.table(out)], [("moe_gate_up", "28.0", "-"), ("matvec_i8", "17.6", "55.5"), ("unused", "-", "-")])
        self.assertIn("under another name): gone_kernel 0.4\n", out)
        self.assertIn("1 of 3 kernels to look at; their percent of the step: A 28.0, B 0.0", out)

    def test_a_module_of_another_name_keeps_its_kernels_share(self):
        rc, out, _ = self.run_tool([line("matvec_i8", extra=" module=matvec_i8_shared")], PROFILE)
        self.assertEqual(rc, 0)
        self.assertEqual(self.table(out)[0][1:2] + self.table(out)[0][7:9], ["matvec_i8_shared", "17.6", "55.5"])

    def test_the_same_pipeline_of_two_starts_is_one_row(self):
        _, out, _ = self.run_tool([line("scale"), line("scale"), line("scale", spec="0:1")])
        self.assertEqual(len(self.table(out)), 2)

    def test_a_kernel_the_driver_did_not_answer_for_is_never_clean(self):
        rc, out, _ = self.run_tool([line("scale"), 'vulkan: pipeline statistics: kernel=silu spec=none error="vkGetPipelineExecutableStatisticsKHR: VK_ERROR_OUT_OF_HOST_MEMORY"',
                                    'vulkan: pipeline statistics: kernel=add spec=none executable="CS" subgroup=64 "Some Count"=3'])
        self.assertEqual(rc, 1)
        self.assertEqual({r[1] for r in self.table(out) if r[0] == "LOOK"}, {"silu", "add"})
        self.assertIn("VK_ERROR_OUT_OF_HOST_MEMORY", out)

    def test_unusable_input_is_2_and_says_why(self):
        rc, out, err = self.run_tool(["vulkan: pipeline statistics: not available: the device has no VK_KHR_pipeline_executable_properties"])
        self.assertEqual((rc, out), (2, ""))
        self.assertIn("the device has no VK_KHR_pipeline_executable_properties", err)
        rc, _, err = self.run_tool(["nothing here"])
        self.assertEqual(rc, 2)
        self.assertIn("--pipeline-stats", err)
        rc, _, err = self.run_tool([line("scale")], "no table\n")
        self.assertEqual(rc, 2)
        self.assertIn("no profile table", err)


if __name__ == "__main__":
    unittest.main()
