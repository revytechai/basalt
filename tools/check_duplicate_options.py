#!/usr/bin/env python3
"""check_duplicate_options.py DIR_OR_FILE...: fails (exit 1) when one source file handles the same command-line option in two `if (a == "--x")` branches.

The second branch of an else-if chain can never run, so the option it was written for silently does nothing (model_run handled --prompt-len twice that way: the stream-file mode never saw its value).
A handler is a line that begins (after an optional `}` and `else`) with `if (<name> == "--option"` where <name> is a plain identifier (a, arg, opt, flag, key); the same option in a body, a
condition or a loop over argv that is not such a branch is not counted. Exit 2 when nothing was scanned: an empty scan proves nothing.
"""
import os
import re
import sys

HANDLER = re.compile(r'^\s*(?:\}\s*)?(?:else\s+)?if\s*\(\s*(?:a|arg|opt|flag|key)\s*==\s*"(--?[A-Za-z0-9][A-Za-z0-9_-]*)"')
SUFFIXES = (".cpp", ".cc", ".hpp", ".txt")


def sources_below(folder):
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if "fixtures" not in d]   # fixtures break the rule on purpose; one is named on the command line to show the check bites
        yield from (os.path.join(root, n) for n in sorted(names) if n.endswith(SUFFIXES))


def files_of(paths):
    for p in paths:
        yield from [p] if os.path.isfile(p) else sources_below(p)


def scan(path, lines):
    """How many handlers the file has, and how many of them can never run (each printed)."""
    seen, handlers, bad = {}, 0, 0
    for number, line in enumerate(lines, 1):
        m = HANDLER.match(line)
        if not m:
            continue
        handlers += 1
        first = seen.setdefault(m.group(1), number)
        if first != number:
            print(f"{path}:{number}: {m.group(1)} is already handled at line {first}: this branch can never run")
            bad += 1
    return handlers, bad


def main(argv):
    scanned = handlers = bad = 0
    for path in files_of(argv[1:]):
        try:
            lines = open(path, encoding="utf-8", errors="replace").read().split("\n")
        except OSError:
            continue
        scanned += 1
        found, wrong = scan(path, lines)
        handlers += found
        bad += wrong
    print(f"check_duplicate_options: {scanned} files, {handlers} handlers, {bad} duplicate(s)")
    if scanned == 0 or handlers == 0:
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
