"""data/vulkan-flags.toml against data/flags.toml: every engine flag Qwen4 takes has exactly one class for a start on a backend other than CUDA, so a flag
added to the table and not classified fails here (and in `tools/flags/gen.py --check`)."""
import copy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.flag_table import load  # noqa: E402
from tools.flags import vulkan_out  # noqa: E402


class VulkanFlagClasses(unittest.TestCase):
    def setUp(self):
        self.table = load()

    def test_every_engine_flag_has_one_class(self):
        self.assertEqual(vulkan_out.problems(self.table, ROOT), [])

    def test_a_new_flag_nobody_classified_fails(self):
        table = copy.deepcopy(self.table)
        table["engine"]["brand-new"] = {"flag": {"value": "N", "type": "int"}, "help": "a flag added without a class"}
        bad = vulkan_out.problems(table, ROOT)
        self.assertTrue(any("--brand-new" in line and "no class" in line for line in bad), bad)
        # a flag of another model only is not Qwen4's to classify
        table["engine"]["brand-new"]["flag"]["models"] = ["gemma4"]
        self.assertEqual(vulkan_out.problems(table, ROOT), [])

    def test_the_table_can_be_wrong_in_each_way(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data").mkdir()
            text = (ROOT / "data" / "vulkan-flags.toml").read_text()
            cases = {
                "a flag in two groups": (text + '\n[[group]]\nclass = "refused"\nwhy = "twice"\nflags = ["spec"]\n', "also in group"),
                "a name that is no flag": (text + '\n[[group]]\nclass = "refused"\nwhy = "no such"\nflags = ["no-such-flag"]\n', "not an engine flag"),
                "a class that is none": (text + '\n[[group]]\nclass = "maybe"\nwhy = "x"\nflags = []\n', "is not one of"),
                "a refusal with no reason": (text + '\n[[group]]\nclass = "refused"\nflags = []\n', "needs `why`"),
                "a harmless flag with no notice": (text + '\n[[group]]\nclass = "harmless"\nflags = []\n', "needs `why`"),
            }
            for what, (changed, want) in cases.items():
                (root / "data" / "vulkan-flags.toml").write_text(changed)
                bad = vulkan_out.problems(self.table, root)
                self.assertTrue(any(want in line for line in bad), f"{what}: {bad}")
            shutil.rmtree(root / "data")

    def test_the_flags_that_change_the_output_are_refused(self):
        groups = vulkan_out.load(ROOT)
        refused = {f for g in groups if g["class"] == "refused" for f in g["flags"]}
        # rope and yarn, routing, adapters, relaxed drafting and images change the text; the start refuses them by name (never ignores them silently)
        for flag in ("rope-scaling", "rope-scale", "rope-freq-base", "rope-freq-scale", "yarn-orig-ctx", "yarn-ext-factor", "yarn-attn-factor", "yarn-beta-fast", "yarn-beta-slow",
                     "route-tail-skip", "route-prior", "adapter", "relaxed-drafting", "vision", "image"):
            self.assertIn(flag, refused)
        for g in groups:   # the notice or the reason is a sentence, not a placeholder
            if g["class"] in ("harmless", "refused"):
                self.assertGreater(len(g["why"]), 30, g)

    def test_the_generated_table_is_current(self):
        self.assertEqual((ROOT / "src/program/cli/backend_flags.inc").read_text(), vulkan_out.flag_rows(ROOT))


if __name__ == "__main__":
    unittest.main()
