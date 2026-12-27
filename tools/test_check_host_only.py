"""tools/check_host_only.py: what it refuses and what it lets through."""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import check_host_only as C  # noqa: E402


class Check(unittest.TestCase):
    def problems(self, host, cuda, exceptions=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "cmake").mkdir()
            (root / C.HOST_ONLY).write_text(host)
            (root / "cmake" / "libs.cmake").write_text(cuda)
            return C.problems(root, exceptions)

    def test_the_same_sources_pass_in_any_order(self):
        self.assertEqual(self.problems("add_library(spec STATIC a.cpp b.cpp)", "add_library(spec STATIC\n  b.cpp\n  a.cpp)"), [])

    def test_a_source_the_host_list_lacks_is_named(self):
        got = self.problems("add_library(spec STATIC a.cpp)", "add_library(spec STATIC a.cpp src/spec/b.cpp)")
        self.assertEqual(got, ["spec: src/spec/b.cpp is in the CUDA build and not in cmake/host_only.cmake"])

    def test_a_source_added_by_target_sources_counts(self):
        got = self.problems("add_library(spec STATIC a.cpp)", "add_library(spec STATIC a.cpp)\ntarget_sources(spec PRIVATE b.c)")
        self.assertEqual(len(got), 1)

    def test_a_test_program_both_builds_make_is_read_too(self):
        self.assertEqual(len(self.problems("add_executable(t a.cpp)", "add_executable(t a.cpp b.cpp)")), 1)

    def test_a_source_in_a_comment_does_not_count_as_listed(self):
        self.assertEqual(len(self.problems("add_library(spec STATIC a.cpp # b.cpp\n)", "add_library(spec STATIC a.cpp b.cpp)")), 1)

    def test_a_target_of_the_cuda_build_alone_is_left_out(self):
        self.assertEqual(self.problems("add_library(spec STATIC a.cpp)", "add_library(spec STATIC a.cpp)\nadd_library(core STATIC c.cu)"), [])

    def test_a_named_exception_passes_and_a_stale_one_fails(self):
        cuda = "add_library(spec STATIC a.cpp b.cpp)"
        self.assertEqual(self.problems("add_library(spec STATIC a.cpp)", cuda, {("spec", "b.cpp")}), [])
        got = self.problems("add_library(spec STATIC a.cpp b.cpp)", cuda, {("spec", "b.cpp")})
        self.assertEqual(got, ["spec: the exception for b.cpp no longer applies"])

    def test_this_repository_passes(self):
        self.assertEqual(C.problems(pathlib.Path(__file__).resolve().parent.parent), [])


if __name__ == "__main__":
    unittest.main()
