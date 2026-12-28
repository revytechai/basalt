#!/usr/bin/env python3
"""Which Vulkan kernels the driver compiled to slow local memory, and what share of the time each one has.

    python3 tools/pipeline_stats.py LOG [LOG ...] [--profile FILE]

LOG is the output (stderr included) of a run with `model_run --pipeline-stats`: one line a pipeline, from
src/backend/vulkan/vk_pipeline_stats.cpp. FILE is the output of a `--profile` or `--window-profile` run, of the same or an
earlier run; each table in it becomes a column of percents of its step.

The rows are sorted by local memory, then stack, then the largest share. A kernel with either above 0 is marked LOOK: a matrix or a
large array chosen by a loop index is the usual cause. The NVIDIA driver adds 0x1000000000 to its Local Memory Size, so
68719476736 is none and 68719476896 is 160 bytes a thread; the tool takes that base off.

Exit status: 0 every kernel is free of both, 1 at least one is marked, 2 the input cannot answer (no statistics, a file that
cannot be read, a profile without a table).
"""
import argparse
import re
import sys

NVIDIA_BASE = 0x1000000000
MARK = "pipeline statistics: "
LOCAL, STACK = "Local Memory Size", "Stack Size"
COLUMNS = ((LOCAL, "local"), (STACK, "stack"), ("Register Count", "regs"), ("Shared Memory Size", "shared"), ("Binary Size", "binary"))
WORD = re.compile(r'"([^"]*)"=(\S+)|\b(\w+)=("[^"]*"|\S+)')
TABLE = "profile of "
TITLE_END = re.compile(r" \(\d+ dispatches|, averaged a step|; GPU time")
NUMBER = re.compile(r"[\d.]+")


class Unusable(Exception):
    """The input cannot answer the question."""


def number(text):
    try:
        return int(text)
    except ValueError:
        return None


def local_bytes(value):
    return value - NVIDIA_BASE if value is not None and value >= NVIDIA_BASE else value


def executables(text):
    """The rows of one pipeline's line: one for each executable, or one without values."""
    base, parts = {"kernel": "", "module": "", "spec": "none", "error": ""}, []
    for stat, value, key, plain in WORD.findall(text):
        if key == "executable":
            parts.append({})
        elif key in base:
            base[key] = plain.strip('"')
        elif stat and parts:
            parts[-1][stat] = number(value)
    for values in parts:
        if LOCAL in values:
            values[LOCAL] = local_bytes(values[LOCAL])
    return [dict(base, values=values) for values in parts or [{}]]


def read_statistics(lines):
    """[{kernel, spec, error, values}], one for each executable of each pipeline, equal ones once; and the lines that say why there are none."""
    rows, refusals = [], []
    for line in lines:
        at = line.find(MARK)
        if at < 0:
            continue
        text = line[at + len(MARK):].strip()
        if not text.startswith("kernel="):
            refusals.append(text)
            continue
        for row in executables(text):
            if row not in rows:
                rows.append(row)
    return rows, refusals


def table_row(line):
    """(kernel, percent) of a line `kernel number number percent`, or None."""
    words = line.split()
    if line[:1].isspace() or len(words) != 4 or not all(NUMBER.fullmatch(w) for w in words[1:]):
        return None
    return words[0], float(words[3])


def read_profile(lines):
    """[(title, {kernel: percent})], one for each table; a `== text` line before it goes into the title."""
    tables, section, rows = [], "", None
    for line in lines:
        line = line.rstrip()
        if line.startswith("== "):
            section = line[3:] + ", "
        elif line.startswith(TABLE):
            rows = {}
            tables.append((section + TITLE_END.split(line[len(TABLE):], maxsplit=1)[0], rows))
        elif line.startswith("GPU busy"):
            rows = None
        elif rows is not None and (row := table_row(line)):
            rows[row[0]] = row[1]
    return [t for t in tables if t[1]]


def marked(row):
    """Local memory or a stack, or a kernel whose driver did not say."""
    return row["error"] != "" or any(row["values"].get(name) is None or row["values"][name] > 0 for name in (LOCAL, STACK))


def order(row, tables):
    values = row["values"]
    known = [float("inf") if values.get(name) is None else values[name] for name in (LOCAL, STACK)]
    return (-known[0], -known[1], -max([t.get(row["kernel"], 0.0) for _, t in tables], default=0.0), row["kernel"], row["spec"])


def column_names(tables):
    """A letter a table, in the order the tables are in."""
    return [chr(ord("A") + i) if i < 26 else "T%d" % i for i in range(len(tables))]


def the_rows(rows, tables):
    """The cells of every row, in the order they are printed."""
    body = []
    for row in sorted(rows, key=lambda r: order(r, tables)):
        cells = ["LOOK" if marked(row) else "", row["module"] or row["kernel"]]
        cells += ["?" if row["values"].get(name) is None else str(row["values"][name]) for name, _ in COLUMNS]
        cells += ["%.1f" % t[row["kernel"]] if row["kernel"] in t else "-" for _, t in tables]
        body.append(cells + [row["spec"] + (" " + row["error"] if row["error"] else "")])
    return body


def the_table(head, body):
    """The lines of the table: the head and every row, in columns of one width."""
    lines = []
    width = [max(len(line[i]) for line in [head] + body) for i in range(len(head))]
    for line in [head] + body:
        cells = [c.ljust(w) if i in (0, 1, len(head) - 1) else c.rjust(w) for i, (c, w) in enumerate(zip(line, width))]
        lines.append("  ".join(cells).rstrip())
    return lines


def the_missing_kernels(seen, tables):
    """The line of the kernels of the profile that the log has no statistics of, or None."""
    missing = sorted({k for _, t in tables for k in t if k not in seen and k != "copy"}, key=lambda k: -max(t.get(k, 0.0) for _, t in tables))
    if not missing:
        return None
    return "in the profile, with no statistics in the log (not made in that run, or under another name): " + \
        ", ".join("%s %.1f" % (k, max(t.get(k, 0.0) for _, t in tables)) for k in missing)


def the_summary(bad, seen, tables, names):
    """The line that names the kernels to look at and their share of the step."""
    shares = ", ".join("%s %.1f" % (n, sum(p for k, p in t.items() if k in bad)) for n, (_, t) in zip(names, tables))
    return "%d of %d kernels to look at%s" % (len(bad), len(seen), "; their percent of the step: " + shares if tables and bad else "")


def report(rows, tables):
    names = column_names(tables)
    out = ["%s: percent of the step, %s" % (n, title) for n, (title, _) in zip(names, tables)]
    head = ["", "kernel"] + [short for _, short in COLUMNS] + names + ["constants"]
    out += the_table(head, the_rows(rows, tables))
    seen = {row["kernel"] for row in rows}
    missing = the_missing_kernels(seen, tables)
    if missing:
        out.append(missing)
    bad = {row["kernel"] for row in rows if marked(row)}
    out.append(the_summary(bad, seen, tables, names))
    return "\n".join(out), bool(bad)


def read_lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except OSError as e:
        raise Unusable("%s: %s" % (path, e.strerror)) from e


def run(logs, profile):
    rows, refusals = read_statistics([line for path in logs for line in read_lines(path)])
    if not rows:
        raise Unusable(refusals[0] if refusals else "no `%s` line in %s (was the run made with --pipeline-stats, and its stderr kept?)" % (MARK.strip(), ", ".join(logs)))
    tables = read_profile(read_lines(profile)) if profile else []
    if profile and not tables:
        raise Unusable("%s has no profile table" % profile)
    return report(rows, tables)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", metavar="LOG")
    ap.add_argument("--profile", metavar="FILE")
    args = ap.parse_args(argv)
    try:
        text, bad = run(args.logs, args.profile)
    except Unusable as e:
        print("pipeline_stats: %s" % e, file=sys.stderr)
        return 2
    print(text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
