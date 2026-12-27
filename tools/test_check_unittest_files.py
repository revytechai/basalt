"""tools/check_unittest_files.py: what it refuses and what it lets through."""
import contextlib
import io
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_unittest_files as C  # noqa: E402

PLAIN = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertTrue(True)\n"
ABSENT = object()   # the folder is not there at all


class Check(unittest.TestCase):
    def tree(self, convert=PLAIN, migrations=PLAIN):
        """A root with the two folders: ABSENT leaves a folder out, None leaves it without a test file."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        for folder, text in (("tools/convert", convert), ("tools/migrations", migrations)):
            if text is ABSENT:
                continue
            (root / folder).mkdir(parents=True)
            if text is not None:
                (root / folder / "test_x.py").write_text(text)
        return root

    def texts(self, root):
        return [t for _, _, t in C.problems(root)]

    def run_main(self, root):
        """What the checker says about the root: its exit code and what it printed."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = C.main([str(root)])
        return rc, out.getvalue()

    def test_plain_unittest_passes(self):
        self.assertEqual(C.problems(self.tree(PLAIN, PLAIN)), [])

    def test_a_pytest_import_is_refused(self):
        for line in ("import pytest", "from pytest import raises", "import pytest.mark"):
            with self.subTest(line=line):
                got = self.texts(self.tree(line + "\n\n" + PLAIN))
                self.assertEqual(len(got), 1)
                self.assertIn("imports pytest", got[0])

    def test_a_test_function_outside_a_testcase_is_refused(self):
        got = self.texts(self.tree(PLAIN + "\n\ndef test_b():\n    assert True\n"))
        self.assertEqual(len(got), 1)
        self.assertIn("test function test_b", got[0])

    def test_a_pytest_style_class_is_refused(self):
        got = self.texts(self.tree(PLAIN + "\n\nclass TestStyle:\n    def test_c(self):\n        assert True\n"))
        self.assertEqual(len(got), 1)
        self.assertIn("class TestStyle is not a unittest.TestCase", got[0])

    def test_a_testcase_base_under_another_name_passes(self):
        text = "from unittest import TestCase\n\n\nclass TestX(TestCase):\n    def test_a(self):\n        pass\n"
        self.assertEqual(C.problems(self.tree(text)), [])

    def test_helpers_that_are_not_tests_pass(self):
        self.assertEqual(C.problems(self.tree(PLAIN + "\n\ndef helper():\n    return 1\n")), [])

    def test_both_folders_are_read_and_the_line_is_named(self):
        root = self.tree("import pytest\n", PLAIN + "\n\ndef test_m():\n    pass\n")
        got = C.problems(root)
        self.assertEqual([(str(p), n) for p, n, _ in got], [("tools/convert/test_x.py", 1), ("tools/migrations/test_x.py", 9)])

    def test_this_repository_passes(self):
        self.assertEqual(C.problems(pathlib.Path(__file__).resolve().parent.parent), [])

    def test_a_folder_that_is_not_there_is_refused(self):
        got = C.problems(self.tree(PLAIN, ABSENT))
        self.assertEqual(len(got), 1)
        self.assertEqual(str(got[0][0]), "tools/migrations")
        self.assertIn("not there", got[0][2])

    def test_a_folder_without_a_test_file_is_refused(self):
        got = C.problems(self.tree(PLAIN, None))
        self.assertEqual(len(got), 1)
        self.assertEqual(str(got[0][0]), "tools/migrations")
        self.assertIn("no test file", got[0][2])

    def test_the_check_fails_on_a_folder_that_is_not_there(self):
        rc, out = self.run_main(self.tree(PLAIN, ABSENT))
        self.assertEqual(rc, 1)
        self.assertIn("tools/migrations", out)

    def test_the_success_line_names_the_number_of_files(self):
        rc, out = self.run_main(self.tree(PLAIN, PLAIN))
        self.assertEqual(rc, 0)
        self.assertIn("2 test files", out)


if __name__ == "__main__":
    unittest.main()
