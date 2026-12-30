#!/usr/bin/env python3
"""tools/check_vulkan_coverage.py - the guard of the Vulkan coverage matrix (data/vulkan-coverage.tsv).

The matrix says what the Vulkan backend reaches of the surface a CUDA user reaches: one row per item, with the
item's status on Vulkan, the test that proves it and who needs it. This checks the matrix against the sources it
was cut from, so a table that lies cannot pass:

  1  an item with no row                the source has an item the table does not name
  2  a row whose source item is gone    the table names an item the source no longer has
  3  an unknown status                  the status is not one of the three
  4  a covered row without a test       covered-and-tested with no test, or with a test that is not registered
  5  a duplicate id and target          two rows with the same key
  6  a missing row with no test         missing with neither a red test nor no-known-path or needs-hardware,
                                        unless the row is on the list of the rows still to fill
  7  a row that grew the list           a key on the list of the rows still to fill that is not on it at the merge
                                        base with main (an unreadable base is an error)
  8  a red test no row names            a red test in tests/red/ that no row of the matrix names
  9  a red test that names no rows      a red test whose rows are not the rows that name it
 10  a red test with no lazy run        a red test that has no lazy fake: a check that only sees the setting
                                         accepted would turn green the moment somebody changed a constant
  11  a red test with no control run     a red test that has no control run: the real path is never shown to reach
                                         the end of the check

What this cannot know: that the test a covered row names exercises the row's item, and that it passed on this
revision. The reviewer of the change that makes a row covered checks the first, and the complete test run checks
the second.

    python3 tools/check_vulkan_coverage.py [ROOT]      ROOT defaults to the repository; exit 0 when the matrix agrees
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

STATUSES = ("covered-and-tested", "implemented-untested", "missing")
REASONS = ("no-known-path", "needs-hardware")
# The fewest words of the sentence after a reason.
REASON_WORDS = 3
COLUMNS = ("id", "target", "status", "test", "needed_by", "source", "ticket", "note")
FLAG_SECTIONS = (("engine", "flag-engine"), ("server", "flag-server"), ("bench", "flag-bench"),
                 ("launcher", "flag-launcher"))
# The rows a source family may name, and the id each family's rows carry.
FAMILY_OF = {
    "flag-engine": "flag-engine", "flag-server": "flag-server", "flag-bench": "flag-bench",
    "flag-launcher": "flag-launcher", "server-api": "server-api", "sampling": "sampling",
    "model": "model", "pack": "pack", "weight-type": "weight-type", "kv": "kv",
    "gpu-mode": "gpu-mode", "slots": "slots", "session-interface": "session-interface",
}
# What of a cmake file is no call: a bracket comment, a line comment, or a quoted argument (a hash inside one starts no comment).
CMAKE_NO_CALL = re.compile(r'#\[(=*)\[.*?\]\1\]|#[^\n]*|"(?:\\.|[^"\\])*"', re.DOTALL)
CTEST_NAME = re.compile(r"\b(?:basalt_cpu_test|basalt_gpu_test|add_test)\s*\(\s*NAME\s+([^\s()]+)")
CTEST_RUN = re.compile(r"\bbasalt_vulkan_run\s*\(\s*([^\s()]+)")
CTEST_ONE = re.compile(r"\bbasalt_vulkan_(?:sync_run|valid_run|rule|rule_bites)\s*\(\s*([^\s()]+)")
# A foreach block: the variable it loops over and the words of its head. The names it loops through are the words
# after the variable, or the list the head names (IN LISTS), so that a name the build builds from the loop can be
# read as the name of one test per name of the loop.
FOREACH = re.compile(r"\bforeach\s*\(\s*(\w+)\s+([^)]*)")
ENDFOREACH = re.compile(r"\bendforeach\s*\(\s*\)")
# A list a variable holds: the set() call that fills it.
SET = re.compile(r"\bset\s*\(\s*(\w+)\s+([^)]*)")
# The folders pytest collects from (pytest.ini): a test file elsewhere, in a build folder say, runs nowhere.
PYTEST_FOLDERS = ("serve/tests", "tools")
# The two kinds of function a python test can be.
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
# What unittest calls the base of a class of tests.
TEST_CASE = "TestCase"
# A virtual method: the keyword, the return type and the specifiers, the name, the parameter list, and the
# tail (const, = 0) that ends in the brace or the semicolon. The middle starts with a character that is
# not a space and ends with one that is not a word character, so it can never match the same text as the
# space before it or as the name after it.
VIRTUAL = re.compile(
    r"virtual\s+(?:[^\w;{\s]|[^;{\s][^;{]*?[^\w;{])?\b(\w+)\s*\([^;{]*\)"
    r"\s*(?:const\s*)?(?:=\s*0\s*)?[{;]", re.S)


class Failure(Exception):
    """The base cannot be read: the check cannot say anything about the matrix."""


# ---------------------------------------------------------------- the table


def read_table(path: Path) -> tuple[list[dict], list[str]]:
    """The table's rows and the lines that are not rows."""
    rows, problems, header = [], [], []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        if line.startswith("#"):
            header.append(line)
            continue
        fields = line.split("\t")
        if len(fields) != len(COLUMNS):
            problems.append(f"data/vulkan-coverage.tsv:{number}: {len(fields)} columns, not {len(COLUMNS)}")
            continue
        rows.append(dict(zip(COLUMNS, fields)))
    return rows, problems


def read_unfilled(path: Path) -> list[str]:
    """The keys of the rows still to fill, one per line: the id and the target, separated by a tab."""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(line)
    return out


# ---------------------------------------------------------------- the cut


def cut_flags(root: Path) -> dict[str, set[str]]:
    """The flags of the table: data/flags.toml, read by its own parser."""
    sys.path.insert(0, str(root))
    from serve.flag_table import load
    table = load(root / "data" / "flags.toml")
    return {prefix: set(table.get(section, {})) for section, prefix in FLAG_SECTIONS}


def cut_routes(root: Path) -> set[str]:
    """The routes the server answers: the declared sets, the API's own document and the dispatch."""
    sys.path.insert(0, str(root))
    from serve.handler import (BOTH_PATHS, MODEL_PATHS, NOT_IMPLEMENTED_FAMILIES, OWN_PAGE_ROUTES,
                               POST_ONLY_PATHS, WEB_PATHS, WEB_PREFIXES)
    from serve.handler_pages import CONFIG_ROUTES
    import serve.api.openapi as openapi
    paths = set(POST_ONLY_PATHS) | set(MODEL_PATHS) | set(OWN_PAGE_ROUTES) | set(WEB_PATHS)
    paths |= set(BOTH_PATHS) | set(CONFIG_ROUTES)
    paths |= {p for p in openapi.spec()["paths"] if "{" not in p}
    text = (root / "serve" / "handler.py").read_text(encoding="utf-8")
    dispatch = text[text.index("def do_GET"):]
    paths |= {p for p in re.findall(r'"(/[^"]*)"', dispatch) if not p.endswith("/")}
    out = {("/ (the page)" if p == "" else p) for p in paths}
    out.add("/web/ and /fonts/ (the page's own files)")
    out.add(", ".join(NOT_IMPLEMENTED_FAMILIES))
    return out


def cut_sampler(root: Path) -> set[str]:
    """The sampler's parameters: the fields of SamplerParams that are not a device array."""
    text = (root / "include" / "basalt" / "kernels" / "sampler.hpp").read_text(encoding="utf-8")
    body = text[text.index("struct SamplerParams {"):]
    body = body[: body.index("\n};")]
    out = set()
    for line in body.splitlines():
        match = re.match(r"\s*(?:const\s+)?[\w:<>]+\s+(\w+)(?:\s*\[[^\]]*\])?\s*=", line)
        if match and "*" not in line.split("=", 1)[0]:
            out.add(match.group(1))
    return out


def cut_models(root: Path) -> set[str]:
    """The models the registry table knows."""
    text = (root / "src" / "models" / "registry_table.cpp").read_text(encoding="utf-8")
    return set(re.findall(r'\{"([^"]+)",\s*"', text))


def cut_packs(root: Path) -> set[str]:
    """The packs the models' own table names."""
    data = json.loads((root / "docs" / "models" / "models.json").read_text(encoding="utf-8"))
    out = set()
    for model in data["models"]:
        out.update(model.get("packs", []))
    return out


def cut_weight_types(root: Path) -> set[str]:
    """The types of the GGUF type table."""
    text = (root / "src" / "artifact" / "gguf_file.cpp").read_text(encoding="utf-8")
    body = text[text.index("ggml_type_name"):]
    body = body[: body.index("\n}")]
    return {f"{number}-{name}" for number, name in re.findall(r'case (\d+):\s*return "(\w+)";', body)}


def adapter_arches(text: str, model_dir: Path) -> list[str]:
    """The architectures one adapter serves: the names its arch() gives, or the constant it returns."""
    match = re.search(r"arch\(\) const override \{ return ([^;]+); \}", text)
    if not match:
        return []
    names = re.findall(r'"([^"]+)"', match.group(1))
    if names:
        return names
    name = match.group(1).strip()
    for header in sorted(model_dir.glob("*.hpp")):
        found = re.search(r'\b%s\s*=\s*"([^"]+)"' % re.escape(name), header.read_text(encoding="utf-8"))
        if found:
            return [found.group(1)]
    return []


def adapter_kv(text: str, model_dir: Path) -> list[str]:
    """The KV formats one adapter takes: the names in its list, or the ones the model file declares."""
    match = re.search(r"kv_formats\(\) const override \{ return \{(.*?)\}; \}", text, re.S)
    if match:
        return re.findall(r'\{"([a-z0-9]+)"', match.group(1))
    call = re.search(r"kv_formats\(\) const override \{ return (\w+)::kv_formats\(\); \}", text)
    if not call:
        return []
    flags = model_dir / "flags.cpp"
    if not flags.is_file():
        return []
    found = re.search(r"KvFormats formats = \{(.*?)\};", flags.read_text(encoding="utf-8"), re.S)
    return re.findall(r'\{"([a-z0-9]+)"', found.group(1)) if found else []


def adapter_gpu_modes(text: str) -> list[str]:
    """The GPU modes one adapter runs: the modes of its GpuModes whose count is not zero."""
    match = re.search(r"gpu_modes\(\) const override \{ return \{([^}]*)\}; \}", text)
    if not match:
        return []
    words = [w.strip() for w in match.group(1).split(",")]
    names = ("peer", "split", "tensor")
    out = []
    for name, word in zip(names, words):
        if not word.startswith("0") and word:
            out.append(name)
    return out


def cut_adapters(root: Path) -> dict[str, set[str]]:
    """The KV formats, the GPU modes and the slot counts of the models' adapters."""
    out = {"kv": set(), "gpu-mode": set(), "slots": set()}
    for adapter in sorted((root / "src" / "models").glob("*/adapter.cpp")):
        text = adapter.read_text(encoding="utf-8")
        arches = adapter_arches(text, adapter.parent)
        for arch in arches:
            for fmt in adapter_kv(text, adapter.parent):
                out["kv"].add(f"{arch}/{fmt}")
            for mode in adapter_gpu_modes(text):
                out["gpu-mode"].add(f"{arch}/{mode}")
        if "max_slots() const override" in text:
            out["slots"].add(adapter.parent.name)
    return out


def cut_session_interface(root: Path) -> set[str]:
    """The virtual methods of the session and of the loaded model."""
    text = (root / "include" / "basalt" / "model" / "adapter.hpp").read_text(encoding="utf-8")
    out = set()
    for cls in ("ModelSession", "LoadedModel"):
        start = text.index("class %s" % cls)
        depth, at = 0, text.index("{", start)
        while True:
            if text[at] == "{":
                depth += 1
            elif text[at] == "}":
                depth -= 1
                if depth == 0:
                    break
            at += 1
        body = text[text.index("{", start): at]
        # a default argument that carries braces (const PrefillCallbacks& = {}) is read without them: the braces
        # would end the parameter list of the pattern, and the method would not be seen at all
        body = body.replace("= {}", "= ")
        for name in VIRTUAL.findall(body):
            out.add(f"{cls}.{name}")
    return out


def cut_all(root: Path) -> dict[str, set[str]]:
    """Every item the sources hold, by the family its rows carry."""
    out: dict[str, set[str]] = {}
    out.update(cut_flags(root))
    out["server-api"] = cut_routes(root)
    out["sampling"] = cut_sampler(root)
    out["model"] = cut_models(root)
    out["pack"] = cut_packs(root)
    out["weight-type"] = cut_weight_types(root)
    out.update(cut_adapters(root))
    out["session-interface"] = cut_session_interface(root)
    return out


# ---------------------------------------------------------------- the mapping


def arch_of(name: str, models: dict[str, str]) -> str:
    """The architecture a model name or an architecture name belongs to."""
    return models.get(name, name)


def row_item(row_id: str, models: dict[str, str]) -> tuple[str, str] | None:
    """The family and the item a row names, or None when the row names no family of the cut."""
    family, _, rest = row_id.partition(":")
    if family not in FAMILY_OF or not rest:
        return None
    if family == "kv":
        model, _, fmt = rest.partition("/")
        return family, f"{arch_of(model, models)}/{fmt}"
    if family == "gpu-mode":
        arch, _, mode = rest.partition("/")
        return family, f"{arch}/{mode}"
    return family, rest


def model_arches(root: Path) -> dict[str, str]:
    """{model name: its architecture}, from the registry table."""
    text = (root / "src" / "models" / "registry_table.cpp").read_text(encoding="utf-8")
    out = {}
    for name, arch in re.findall(r'\{"([^"]+)",\s*"([^"]+)"', text):
        out[name] = arch
    return out


# ---------------------------------------------------------------- the tests


def cmake_code(text: str) -> str:
    """The calls of a cmake file: without its comments, and with every quoted argument that holds a call's text emptied."""
    def keep(match: re.Match) -> str:
        found = match.group(0)
        if found.startswith("#"):
            return ""
        return '""' if "(" in found else found
    return CMAKE_NO_CALL.sub(keep, text)


def variable_lists(texts: list[str]) -> dict[str, list[str]]:
    """The lists the cmake files fill: every set() call names a variable and the words it holds."""
    out: dict[str, list[str]] = {}
    for text in texts:
        for name, words in SET.findall(text):
            out.setdefault(name, []).extend(words.split())
    return out


def block_end(text: str, at: int) -> int:
    """Where a foreach block ends: the endforeach() that closes it."""
    depth = 1
    while True:
        end = ENDFOREACH.search(text, at)
        if end is None:
            return len(text)
        head = FOREACH.search(text, at)
        if head is not None and head.start() < end.start():
            depth += 1
            at = head.end()
            continue
        depth -= 1
        if depth == 0:
            return end.start()
        at = end.end()


def foreach_blocks(text: str, lists: dict[str, list[str]]) -> list[tuple[str, list[str], int, int]]:
    """The foreach blocks of a cmake file: the variable each loops over, the names it loops through and the span
    of the block, so that a name built from a loop is read only where the loop is."""
    out = []
    at = 0
    while True:
        head = FOREACH.search(text, at)
        if head is None:
            return out
        var, words = head.group(1), head.group(2).split()
        if words[:1] == ["IN"]:
            values = lists.get(words[2], []) if words[1:2] == ["LISTS"] else words[2:]
        else:
            values = words
        out.append((var, values, head.start(), block_end(text, head.end())))
        at = head.end()


def loop_names(name: str, blocks: list[tuple[str, list[str], int, int]], at: int) -> set[str]:
    """The names a name the build builds from a loop stands for: one per name of the loop."""
    out = set()
    for var, values, start, end in blocks:
        if not start < at < end or "${%s}" % var not in name:
            continue
        for value in values:
            out.add(name.replace("${%s}" % var, value))
    return out


def registration_names(name: str, blocks: list[tuple[str, list[str], int, int]], at: int) -> set[str]:
    """The names one registration call registers: the name itself, or one per name of the loop it is built from."""
    if "${" not in name:
        return {name}
    return loop_names(name, blocks, at)


def cmake_tests(text: str, lists: dict[str, list[str]]) -> set[str]:
    """The names one cmake file registers as tests: the name of every call that registers one, and the name the
    build gives the twin of a vulkan run (the same test on the gpu drivers). A call in a comment registers nothing."""
    text = cmake_code(text)
    blocks = foreach_blocks(text, lists)
    one_queue = set(lists.get("_vk_one_queue_names", []))
    out = set()
    for pattern in (CTEST_NAME, CTEST_ONE):
        for match in pattern.finditer(text):
            out |= registration_names(match.group(1), blocks, match.start())
    for match in CTEST_RUN.finditer(text):
        for name in registration_names(match.group(1), blocks, match.start()):
            out.add(name)
            out.add(name + "_gpu")
            if name in one_queue:
                out.add(name + "_oneq")
    return out


def base_name(base: ast.expr) -> str:
    """The last word of a class's base: TestCase of unittest.TestCase."""
    if isinstance(base, ast.Attribute):
        return base.attr
    return base.id if isinstance(base, ast.Name) else ""


def test_classes(modules: list[ast.Module]) -> set[str]:
    """The names of the classes that come from a TestCase, over the test files together: one file's class may be the
    base of another's."""
    bases = {node.name: {base_name(base) for base in node.bases}
             for module in modules for node in module.body if isinstance(node, ast.ClassDef)}
    out = {name for name, of in bases.items() if any(base.endswith(TEST_CASE) for base in of)}
    while more := {name for name, of in bases.items() if of & out} - out:
        out |= more
    return out


def collected_tests(module: ast.Module, cases: set[str]) -> list[str]:
    """The tests pytest collects from a python file: the functions test_* of the file itself, and those of a class that
    is named Test* or is one of `cases`. A function inside another one, or in a string, is none."""
    out = []
    for node in module.body:
        if isinstance(node, ast.ClassDef) and (node.name in cases or node.name.startswith("Test")):
            out += [item for item in node.body if isinstance(item, FUNCTIONS)]
        elif isinstance(node, FUNCTIONS):
            out.append(node)
    return [node.name for node in out if node.name.startswith("test_")]


def python_tests(root: Path) -> set[str]:
    """The python test files of the repository, and the tests in them as FILE::TEST."""
    modules = {path.relative_to(root).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
               for folder in PYTEST_FOLDERS for path in sorted((root / folder).rglob("test_*.py"))}
    cases = test_classes(list(modules.values()))
    out = set()
    for rel, module in modules.items():
        names = collected_tests(module, cases)
        if names:   # a file without a test proves nothing
            out.add(rel)
            out.update(f"{rel}::{name}" for name in names)
    return out


def registered_tests(root: Path) -> set[str]:
    """The names the build registers as tests, and the python test files and functions it holds.

    A test is named by the build in the call that registers it: `basalt_cpu_test(NAME x ...)`, `basalt_gpu_test`,
    `add_test` and the vulkan runs name one test each, and a name the build builds from a loop (a foreach over the
    names of the cases) names one test per name of the loop. A program is not a test: only a name a call registers
    counts, so a library's program and a program of the red set (under tests/red/, which no build file registers)
    can prove nothing.
    """
    paths = [root / "CMakeLists.txt"] + sorted((root / "cmake").rglob("*.cmake"))
    texts = [cmake_code(path.read_text(encoding="utf-8")) for path in paths]
    lists = variable_lists(texts)
    out = set()
    for text in texts:
        out |= cmake_tests(text, lists)
    out |= python_tests(root)
    return out


def is_registered(name: str, registered: set[str]) -> bool:
    """Whether the build registers a test under this name: the name itself, and nothing that only begins like it."""
    return name in registered


def red_tests(root: Path) -> dict[str, dict]:
    """The red set: every entry under tests/red/, by its place."""
    out = {}
    base = root / "tests" / "red"
    if not base.is_dir():
        return out
    for entry in sorted(base.rglob("entry.json")):
        out[entry.parent.relative_to(root).as_posix()] = json.loads(entry.read_text(encoding="utf-8"))
    return out


def base_rows(root: Path) -> set[str] | None:
    """The rows of the matrix at the merge base with main that were not on the list of the rows still to fill, or None when the
    base has no matrix. An item that is new since then is not among them: it may join the list."""
    matrix, listed = base_file(root, "data/vulkan-coverage.tsv"), base_file(root, "data/vulkan-coverage-unfilled.txt")
    if matrix is None:
        return None
    rows = {"\t".join(line.split("\t")[:2]) for line in matrix if not line.startswith("#")}
    return rows - set(listed or [])


def base_file(root: Path, name: str) -> list[str] | None:
    """The lines of a file at the merge base with main, or None when the base does not have it."""
    try:
        base = subprocess.run(["git", "merge-base", "HEAD", "main"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError) as error:
        raise Failure(f"the merge base with main cannot be read: {error}") from error
    if not base:
        raise Failure("the merge base with main cannot be read: git named no commit")
    shown = subprocess.run(["git", "show", f"{base}:{name}"], cwd=root,
                           capture_output=True, text=True)
    if shown.returncode != 0:
        return None
    return [line for line in shown.stdout.splitlines() if line.strip()]


# ---------------------------------------------------------------- the checks


def check_statuses(rows: list[dict]) -> list[str]:
    """Every row's status is one of the three."""
    return [f"{row['id']}: the status {row['status']!r} is not one of {', '.join(STATUSES)}"
            for row in rows if row["status"] not in STATUSES]


def check_duplicates(rows: list[dict]) -> list[str]:
    """No two rows have the same id and target."""
    seen, out = set(), []
    for row in rows:
        key = (row["id"], row["target"])
        if key in seen:
            out.append(f"{row['id']} ({row['target']}): a second row with the same id and target")
        seen.add(key)
    return out


def check_covered(rows: list[dict], registered: set[str]) -> list[str]:
    """A covered row names a test, and every test it names is registered."""
    out = []
    for row in rows:
        if row["status"] != "covered-and-tested":
            continue
        out += check_covered_row(row, registered)
    return out


def check_covered_row(row: dict, registered: set[str]) -> list[str]:
    """One covered row: it names a test, and every test it names is registered."""
    if not row["test"].strip():
        return [f"{row['id']}: covered-and-tested with no test"]
    out = []
    for name in (n.strip() for n in row["test"].split(",")):
        out += check_covered_name(row["id"], name, registered)
    return out


def check_covered_name(row_id: str, name: str, registered: set[str]) -> list[str]:
    """One test a covered row names: a python file of the repository, or a test the build registers."""
    if not name:
        return []
    if name.endswith(".py"):
        if name not in registered:
            return [f"{row_id}: the test {name} is not a test file of the repository"]
        return []
    if not is_registered(name, registered):
        return [f"{row_id}: the test {name} is not registered"]
    return []


def check_items(rows: list[dict], items: dict[str, set[str]], models: dict[str, str]) -> list[str]:
    """Every item of the sources has a row, and every row names an item the sources still have."""
    out = []
    named: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        item = row_item(row["id"], models)
        if item is None:
            continue
        named.setdefault(item, []).append(row["id"])
    for family, keys in sorted(items.items()):
        for key in sorted(keys):
            if (family, key) not in named:
                out.append(f"{family}:{key}: an item of the source with no row")
    for row in rows:
        item = row_item(row["id"], models)
        if item is None:
            continue
        family, key = item
        if key not in items.get(family, set()):
            out.append(f"{row['id']} ({row['target']}): the source item {family}:{key} is gone")
    return out


def is_reason(test: str) -> bool:
    """Whether the test column gives a reason: one of the two words, a colon and a sentence."""
    word, colon, sentence = test.partition(":")
    return word in REASONS and bool(colon) and len(re.findall(r"\w+", sentence)) >= REASON_WORDS


def check_missing(rows: list[dict], unfilled: list[str], red: dict[str, dict]) -> list[str]:
    """A missing row has a red test, or one of the two reasons, unless it is still to fill."""
    out = []
    listed = set(unfilled)
    for row in rows:
        if row["status"] != "missing":
            continue
        test = row["test"].strip()
        if test.startswith("tests/red/"):
            if test not in red:
                out.append(f"{row['id']}: the red test {test} is not in the red set")
            continue
        if is_reason(test):
            continue
        if f"{row['id']}\t{row['target']}" in listed:
            continue
        out.append(f"{row['id']}: missing with neither a red test nor no-known-path or needs-hardware")
    return out


def check_unfilled(rows: list[dict], unfilled: list[str], filled: set[str] | None) -> list[str]:
    """The list of the rows still to fill names exactly the missing rows that lack a test and a reason, and no row of
    `filled`: the rows that main has and does not list."""
    out = []
    wanted = {f"{row['id']}\t{row['target']}" for row in rows
              if row["status"] == "missing" and not row["test"].strip()}
    for key in unfilled:
        if key not in wanted:
            out.append(f"{key.replace(chr(9), ' ')}: on the list of the rows still to fill, but the row has a test or is not missing")
    for key in sorted(wanted):
        if key not in set(unfilled):
            out.append(f"{key.replace(chr(9), ' ')}: missing with neither a red test nor a reason, and not on the list")
    for key in unfilled:
        if key in (filled or set()):
            out.append(f"{key.replace(chr(9), ' ')}: on the list of the rows still to fill, but main has the row and does not list it")
    return out


def check_red(rows: list[dict], red: dict[str, dict]) -> list[str]:
    """Every red test is named by a row, and the rows it names are the rows that name it."""
    out = []
    named_by = {row["test"].strip(): row["id"] for row in rows if row["test"].strip().startswith("tests/red/")}
    for path, entry in sorted(red.items()):
        if path not in named_by:
            out.append(f"{path}: a red test that no row of the matrix names")
        rows_named = entry.get("rows", [])
        if not rows_named:
            out.append(f"{path}: the red test names no row of the matrix")
        if "lazy" not in entry.get("subjects", []):
            out.append(f"{path}: the red test has no lazy run: a check that only sees the setting accepted would turn "
                       "green the moment somebody changed a constant")
        if "control" not in entry.get("subjects", []):
            out.append(f"{path}: the red test has no control run: the real path is never shown to reach the end of the "
                       "check")
        out += check_red_rows(path, rows, rows_named)
    return out


def check_red_rows(path: str, rows: list[dict], rows_named: list[str]) -> list[str]:
    """The rows that name a red test and the rows its entry names: the same set. Each row that is missing from the entry
    and each row the entry names that does not name the test is named."""
    out = []
    named_here = {row["id"] for row in rows if row["test"].strip() == path}
    named_by_entry = {str(one) for one in rows_named}
    for row_id in sorted(named_here - named_by_entry):
        out.append(f"{path}: the row {row_id} names this red test and the entry does not name it")
    for row_id in sorted(named_by_entry - named_here):
        if not any(row["id"] == row_id for row in rows):
            out.append(f"{path}: the row {row_id} it names is not in the matrix")
        else:
            out.append(f"{path}: the row {row_id} does not name this red test")
    return out


def check(root: Path) -> list[str]:
    """Every problem the matrix has, one per line."""
    rows, problems = read_table(root / "data" / "vulkan-coverage.tsv")
    unfilled = read_unfilled(root / "data" / "vulkan-coverage-unfilled.txt")
    items = cut_all(root)
    models = model_arches(root)
    registered = registered_tests(root)
    red = red_tests(root)
    filled = base_rows(root)
    out = list(problems)
    out += check_statuses(rows)
    out += check_duplicates(rows)
    out += check_covered(rows, registered)
    out += check_items(rows, items, models)
    out += check_missing(rows, unfilled, red)
    out += check_unfilled(rows, unfilled, filled)
    out += check_red(rows, red)
    return out


def main(argv: list[str]) -> int:
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent.parent
    try:
        found = check(root)
    except Failure as error:
        print(f"vulkan coverage: {error}")
        return 2
    for line in found:
        print(f"vulkan coverage: {line}")
    print("vulkan coverage: the matrix agrees with the sources" if not found else
          f"vulkan coverage: {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
