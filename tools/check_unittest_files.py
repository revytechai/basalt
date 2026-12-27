#!/usr/bin/env python3
"""tools/check_unittest_files.py - the test files of tools/convert and tools/migrations run under plain unittest.

ctest runs both folders with `python -m unittest discover -s <folder> -p "test_*.py"`, in an environment that need not have pytest
(it is in the group "test" of uv.lock). A file there that imports pytest fails to import under unittest; a test function at the top
of a module, or a class named Test* that is not a unittest.TestCase, is collected by pytest and silently never run by unittest. This
fails on all three, naming file, line and what is wrong.

    python3 tools/check_unittest_files.py [ROOT]      ROOT defaults to the repository; exit 0 when every file is plain unittest
A folder that is not there, or that holds no test file, is a failure with the folder's name: unittest would run nothing there.
The success line says how many files were examined, so a check that examined nothing cannot look like a check that passed.
"""
import ast
import pathlib
import sys

FOLDERS = ("tools/convert", "tools/migrations")
PYTEST_IMPORT = "imports pytest, which unittest's environment need not have"


def is_pytest(name):
    return name == "pytest" or name.startswith("pytest.")


def imports_pytest(node):
    if isinstance(node, ast.Import):
        return any(is_pytest(alias.name) for alias in node.names)
    return isinstance(node, ast.ImportFrom) and bool(node.module) and is_pytest(node.module)


def is_testcase(cls):
    return any(ast.unparse(base).split(".")[-1].endswith("TestCase") for base in cls.bases)


def never_run(node):
    """What is wrong with one top-level node, as a sentence, or None: a test that unittest would not run."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
        return "test function %s outside a unittest.TestCase: unittest does not run it" % node.name
    if isinstance(node, ast.ClassDef) and node.name.startswith("Test") and not is_testcase(node):
        return "class %s is not a unittest.TestCase: unittest does not run its tests" % node.name
    return None


def file_problems(path):
    """[(line, text)] of one test file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = [(node.lineno, PYTEST_IMPORT) for node in ast.walk(tree) if imports_pytest(node)]
    for node in tree.body:
        text = never_run(node)
        if text:
            found.append((node.lineno, text))
    return sorted(found)


def problems(root):
    """[(path, line, text)] of every problem: a folder that is not there, or that holds no test file, is one."""
    out = []
    for folder in FOLDERS:
        where = root / folder
        if not where.is_dir():
            out.append((folder, 0, "the folder is not there: unittest would run nothing there"))
            continue
        paths = sorted(where.glob("test_*.py"))
        if not paths:
            out.append((folder, 0, "the folder holds no test file: unittest would run nothing there"))
            continue
        for path in paths:
            out += [(path.relative_to(root), line, text) for line, text in file_problems(path)]
    return out


def count_files(root):
    """How many test files were examined."""
    n = 0
    for folder in FOLDERS:
        where = root / folder
        if where.is_dir():
            n += len(list(where.glob("test_*.py")))
    return n


def main(argv):
    root = pathlib.Path(argv[0]).resolve() if argv else pathlib.Path(__file__).resolve().parent.parent
    found = problems(root)
    for path, line, text in found:
        print("%s:%d: %s" % (path, line, text))
    if found:
        print("unittest files: %d problem(s): tests in %s run under plain unittest" % (len(found), " and ".join(FOLDERS)))
        return 1
    print("unittest files: %d test files of %s are plain unittest" % (count_files(root), " and ".join(FOLDERS)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
