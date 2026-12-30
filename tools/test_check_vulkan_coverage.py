import subprocess
#!/usr/bin/env python3
"""tools/test_check_vulkan_coverage.py - the guard's own tests: every failure it can report, with the fault planted.

    python3 -m pytest tools/test_check_vulkan_coverage.py
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("vulkan_coverage_guard", ROOT / "tools" / "check_vulkan_coverage.py")
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


def row(ident, status="implemented-untested", test="", target="all"):
    """One row of the matrix."""
    return {"id": ident, "target": target, "status": status, "test": test, "needed_by": "qwen4",
            "source": "data/flags.toml:1", "ticket": "2907", "note": ""}


def red_entry(rows):
    """One entry of the red set, with the five runs its program answers."""
    return {"rows": rows, "code": "flag-refused", "subjects": ["real", "right", "wrong", "lazy", "control"]}


def test_an_item_with_no_row_is_named():
    rows = [row("flag-engine:model")]
    items = {"flag-engine": {"model", "tokens"}}
    found = guard.check_items(rows, items, {})
    assert any("flag-engine:tokens" in line for line in found), found


def test_a_row_whose_source_item_is_gone_is_named():
    rows = [row("flag-engine:model", status="covered-and-tested", test="a_test")]
    items = {"flag-engine": {"tokens"}}
    found = guard.check_items(rows, items, {})
    assert any("flag-engine:model" in line and "gone" in line for line in found), found


def test_a_missing_row_may_not_keep_an_item_the_source_dropped():
    rows = [row("flag-engine:model", status="missing"), row("flag-engine:tokens")]
    items = {"flag-engine": {"tokens"}}
    found = guard.check_items(rows, items, {})
    assert any("flag-engine:model" in line and "gone" in line for line in found), found


def test_every_row_that_names_an_item_the_source_dropped_is_named():
    rows = [row("flag-engine:model", status="missing"),
            row("flag-engine:model", status="implemented-untested", target="one")]
    items = {"flag-engine": {"tokens"}}
    found = guard.check_items(rows, items, {})
    assert len([line for line in found if "flag-engine:model" in line and "gone" in line]) == 2, found


def test_an_unknown_status_is_named():
    rows = [row("flag-engine:model", status="half-done")]
    found = guard.check_statuses(rows)
    assert found, found
    assert "flag-engine:model" in found[0], found


def test_a_covered_row_without_a_test_is_named():
    rows = [row("flag-engine:model", status="covered-and-tested", test="")]
    found = guard.check_covered(rows, {"a_test"})
    assert found, found
    assert "flag-engine:model" in found[0], found


def test_a_covered_row_with_a_test_that_is_not_registered_is_named():
    rows = [row("flag-engine:model", status="covered-and-tested", test="no_such_test")]
    found = guard.check_covered(rows, {"a_test"})
    assert found, found
    assert "no_such_test" in found[0], found


def test_a_duplicate_id_and_target_is_named():
    rows = [row("flag-engine:model"), row("flag-engine:model")]
    found = guard.check_duplicates(rows)
    assert found, found
    assert "flag-engine:model" in found[0], found


def test_a_missing_row_with_neither_a_test_nor_a_reason_is_named():
    rows = [row("flag-engine:model", status="missing")]
    found = guard.check_missing(rows, [], {})
    assert found, found
    assert "flag-engine:model" in found[0], found


def test_a_missing_row_with_a_reason_is_accepted():
    rows = [row("flag-engine:model", status="missing", test="needs-hardware: the device is needed")]
    assert guard.check_missing(rows, [], {}) == []


def test_a_missing_row_on_the_list_of_the_rows_still_to_fill_is_accepted():
    rows = [row("flag-engine:model", status="missing")]
    found = guard.check_missing(rows, ["flag-engine:model\tall"], {})
    assert found == [], found


def test_a_row_that_main_has_and_does_not_list_may_not_join_the_list():
    rows = [row("flag-engine:model", status="missing")]
    found = guard.check_unfilled(rows, ["flag-engine:model\tall"], {"flag-engine:model\tall"})
    assert any("flag-engine:model" in line and "does not list it" in line for line in found), found


def test_a_new_item_of_the_sources_may_join_the_list():
    rows = [row("flag-engine:model", status="missing")]
    found = guard.check_unfilled(rows, ["flag-engine:model\tall"], {"flag-engine:tokens\tall"})
    assert found == [], found


def git(root, *words):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.hooksPath=/dev/null", *words],
                   cwd=root, check=True, capture_output=True)


def test_the_rows_of_main_are_read_at_the_merge_base(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "vulkan-coverage.tsv").write_text("# head\na\tall\tmissing\nb\tall\tcovered-and-tested\n", encoding="utf-8")
    (data / "vulkan-coverage-unfilled.txt").write_text("a\tall\n", encoding="utf-8")
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "one")
    assert guard.base_rows(tmp_path) == {"b\tall"}


def test_a_red_test_no_row_names_is_named():
    rows = [row("flag-engine:model")]
    red = {"tests/red/flag-engine/rope-scaling": red_entry(["flag-engine:model"])}
    found = guard.check_red(rows, red)
    assert any("rope-scaling" in line for line in found), found


def test_a_red_test_that_names_no_rows_is_named():
    rows = [row("flag-engine:model", status="missing", test="tests/red/flag-engine/rope-scaling")]
    red = {"tests/red/flag-engine/rope-scaling": red_entry([])}
    found = guard.check_red(rows, red)
    assert any("names no row" in line for line in found), found


def test_a_red_test_that_names_another_row_is_named():
    rows = [row("flag-engine:model", status="missing", test="tests/red/flag-engine/rope-scaling"),
            row("flag-engine:tokens", status="missing")]
    red = {"tests/red/flag-engine/rope-scaling": red_entry(["flag-engine:tokens"])}
    found = guard.check_red(rows, red)
    assert any("does not name this red test" in line for line in found), found


def test_a_row_that_names_a_red_test_the_entry_does_not_name_is_named():
    """A row names the test and the entry does not name that row: the entry is missing it."""
    rows = [row("flag-engine:model", status="missing", test="tests/red/flag-engine/rope-scaling"),
            row("flag-engine:model-2", status="missing", test="tests/red/flag-engine/rope-scaling")]
    red = {"tests/red/flag-engine/rope-scaling": red_entry(["flag-engine:model"])}
    found = guard.check_red(rows, red)
    assert any("the row flag-engine:model-2 names this red test and the entry does not name it" in line
               for line in found), found


def test_a_row_the_entry_names_that_the_matrix_does_not_name_back_is_named():
    """The entry names a row that does not name the test: the entry has a row too many."""
    rows = [row("flag-engine:model", status="missing", test="tests/red/flag-engine/rope-scaling"),
            row("flag-engine:tokens", status="missing")]
    red = {"tests/red/flag-engine/rope-scaling": red_entry(["flag-engine:model", "flag-engine:tokens"])}
    found = guard.check_red(rows, red)
    assert any("the row flag-engine:tokens does not name this red test" in line for line in found), found


def test_a_red_test_with_no_lazy_run_is_named():
    rows = [row("flag-engine:model", status="missing", test="tests/red/flag-engine/rope-scaling")]
    entry = red_entry(["flag-engine:model"])
    del entry["subjects"]
    found = guard.check_red(rows, {"tests/red/flag-engine/rope-scaling": entry})
    assert any("no lazy run" in line for line in found), found


def test_a_red_test_with_no_control_run_is_named():
    rows = [row("flag-engine:model", status="missing", test="tests/red/flag-engine/rope-scaling")]
    entry = red_entry(["flag-engine:model"])
    entry["subjects"] = ["real", "right", "wrong", "lazy"]
    found = guard.check_red(rows, {"tests/red/flag-engine/rope-scaling": entry})
    assert any("no control run" in line for line in found), found


def test_a_program_of_the_red_set_is_not_a_registered_test():
    registered = guard.registered_tests(ROOT)
    assert "red_slots_test" not in registered
    assert "red_rope_scaling_test" not in registered


def test_a_program_of_a_library_is_not_a_registered_test():
    registered = guard.registered_tests(ROOT)
    assert "vulkan_dense_formats" not in registered


def test_a_name_that_only_begins_like_a_registered_one_is_not_registered():
    registered = guard.registered_tests(ROOT)
    assert guard.is_registered("model_vulkan_test", registered)
    assert not guard.is_registered("model_vulkan_test_typo", registered)


def test_the_tests_the_build_registers_are_registered_by_their_names():
    registered = guard.registered_tests(ROOT)
    for name in ("model_vulkan_test", "policy_test", "vulkan_dense_formats_bf16", "hc_ple_vulkan_ple_block_test",
                 "vulkan_stq_parity_rows", "serve/tests/test_config.py"):
        assert name in registered, name


def test_the_cut_sees_a_virtual_method_whose_default_argument_carries_braces():
    items = guard.cut_session_interface(ROOT)
    assert "ModelSession.prefill_embeddings" in items, sorted(items)


def test_the_matrix_of_this_repository_agrees_with_its_sources():
    try:
        found = guard.check(ROOT)
    except guard.Failure as error:
        pytest.skip(f"the merge base with main cannot be read here: {error}")
    assert found == []


def test_a_python_file_without_a_test_is_not_registered(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "test_empty.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "tools" / "test_full.py").write_text("def test_it():\n    pass\n", encoding="utf-8")
    assert guard.python_tests(tmp_path) == {"tools/test_full.py", "tools/test_full.py::test_it"}


def test_a_python_file_pytest_does_not_collect_is_not_registered(tmp_path):
    for folder in ("serve/tests", "build/tools"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "serve/tests" / "test_there.py").write_text("def test_there():\n    pass\n", encoding="utf-8")
    (tmp_path / "build/tools" / "test_copy.py").write_text("def test_copy():\n    pass\n", encoding="utf-8")
    assert guard.python_tests(tmp_path) == {"serve/tests/test_there.py", "serve/tests/test_there.py::test_there"}


def test_the_folders_of_the_python_tests_are_the_ones_of_pytest_ini():
    ini = (Path(guard.__file__).resolve().parents[1] / "pytest.ini").read_text(encoding="utf-8")
    line = next(line for line in ini.splitlines() if line.startswith("testpaths"))
    assert tuple(line.split("=", 1)[1].split()) == guard.PYTEST_FOLDERS


def test_a_call_in_a_comment_registers_nothing():
    text = "# add_test(NAME not_a_test COMMAND x)\nadd_test(NAME a_test COMMAND x)\n"
    assert guard.cmake_tests(text, {}) == {"a_test"}


def cmake_tree(tmp_path, text):
    """A tree whose only cmake file holds `text`."""
    (tmp_path / "CMakeLists.txt").write_text(text, encoding="utf-8")
    (tmp_path / "cmake").mkdir()
    return tmp_path


@pytest.mark.parametrize("text", [
    "# set(_cases ghost)\nforeach(c IN LISTS _cases)\n  add_test(NAME ${c} COMMAND x)\nendforeach()\n",
    "add_test(NAME real COMMAND x) # add_test(NAME ghost COMMAND x)\n",
    "#[[\nadd_test(NAME ghost COMMAND x)\n]]\n",
    'message("add_test(NAME ghost COMMAND x)")\n',
])
def test_a_name_in_a_cmake_comment_or_string_is_not_registered(tmp_path, text):
    assert "ghost" not in guard.registered_tests(cmake_tree(tmp_path, text))


def test_a_hash_inside_a_cmake_string_ends_nothing(tmp_path):
    text = ('set(_mark "#")  # a comment\nset(_cases one two)\nforeach(c IN LISTS _cases)\n'
            '  add_test(NAME ${c} COMMAND x "#")\nendforeach()\n')
    assert {"one", "two"} <= guard.registered_tests(cmake_tree(tmp_path, text))


@pytest.mark.parametrize("text", [
    "def outer():\n    def test_fake():\n        pass\n",
    '"""\ndef test_fake():\n"""\n',
    "class Helper:\n    def test_fake(self):\n        pass\n",
])
def test_a_python_function_pytest_does_not_collect_is_not_registered(tmp_path, text):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "test_none.py").write_text(text, encoding="utf-8")
    assert guard.python_tests(tmp_path) == set()


def test_the_methods_of_a_test_class_are_registered(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "test_two.py").write_text(
        "import unittest\nclass Rules(unittest.TestCase):\n    def test_a(self):\n        pass\n"
        "class More(Rules):\n    def test_b(self):\n        pass\nclass TestLast:\n    async def test_c(self):\n        pass\n",
        encoding="utf-8")
    names = {name for name in guard.python_tests(tmp_path) if "::" in name}
    assert names == {f"tools/test_two.py::{name}" for name in ("test_a", "test_b", "test_c")}


@pytest.mark.parametrize("reason,accepted", [
    ("needs-hardware: two cards in one host", True),
    ("no-known-path: the format has no public description", True),
    ("needs-hardwarexy", False), ("needs-hardware:.", False), ("needs-hardware", False),
    ("needs-hardware:", False), ("needs-hardwarexy: two cards in one host", False), ("two cards in one host", False),
])
def test_a_reason_is_one_of_the_two_words_and_a_sentence(reason, accepted):
    row = {"id": "kv:x", "target": "all", "status": "missing", "test": reason}
    assert (guard.check_missing([row], [], {}) == []) is accepted


def test_a_class_whose_base_is_in_another_test_file_is_registered(tmp_path):
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "test_base.py").write_text("import unittest\nclass Rig(unittest.TestCase):\n    pass\n", encoding="utf-8")
    (tmp_path / "tools" / "test_uses.py").write_text(
        "from tools import test_base\nclass Uses(test_base.Rig):\n    def test_it(self):\n        pass\n", encoding="utf-8")
    assert guard.python_tests(tmp_path) == {"tools/test_uses.py", "tools/test_uses.py::test_it"}
