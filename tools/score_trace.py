#!/usr/bin/env python3
"""The engine's teacher-forced score rows as a BGPUTR1 trace (#2901), so model_run --compare-traces and --teacher read them.

The CUDA engine's serving path scores a fixed token stream: `GEN 1 temperature=0 score=N score_top=0 ppl_t=1 <ids>` with
`--ppl-out FILE` writes, for every position p from N to len(ids) - 2, one binary row: the position (int64), the target
ids[p + 1] (int32) and the full row of n_vocab log probabilities (float32) predicting it (include/basalt/program/ppl_gate.hpp).
A trace (tests/offload/trace_compare.hpp) is the magic "BGPUTR1\\0", n_vocab and the step count (int64), the token fed after each
step (int32), then each step's row (float32 [steps][n_vocab]). Row p becomes step p - N, and the token fed after it is the target
ids[p + 1]: model_run --teacher feeds exactly those, so a Vulkan run reads the same text the engine scored.

  score_trace.py rows ROWS --n-vocab V --out TRACE [--tokens-file IDS --first N]
      ROWS from --ppl-out; with the stream's ids and N, the positions and targets are checked against them.
  score_trace.py normalize TRACE --out TRACE2
      each row minus its log-sum-exp: a trace of raw logits (model_run's) as log probabilities, so `max |dlogit|` compares like
      with like against the engine's rows (KL and top-1 do not depend on it).

The rows hold the whole distribution, so the KL that model_run --compare-traces prints is exact, not a top-k estimate.
Exit 0, or 2 with the reason.
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

MAGIC = b"BGPUTR1\0"
HEAD = struct.Struct("<qi")   # a score row's position and target


class Refused(Exception):
    pass


def read_ids(path: Path) -> list[int]:
    text = path.read_text().strip()
    parts = text.replace("\n", ",").replace(" ", ",").split(",")
    return [int(t) for t in parts if t.strip()]


def read_rows(path: Path, n_vocab: int) -> tuple[list[int], list[int], list[bytes]]:
    if n_vocab < 1:
        raise Refused("--n-vocab must be positive")
    data = path.read_bytes()
    size = HEAD.size + 4 * n_vocab
    if len(data) == 0 or len(data) % size != 0:
        raise Refused(f"{path}: {len(data)} bytes is not whole rows of {size} bytes (int64 position, int32 target, {n_vocab} float32)")
    pos, tgt, rows = [], [], []
    for at in range(0, len(data), size):
        p, t = HEAD.unpack_from(data, at)
        if not 0 <= t < n_vocab:
            raise Refused(f"{path}: row {len(pos)}: target {t} is outside the vocabulary")
        if pos and p != pos[-1] + 1:
            raise Refused(f"{path}: row {len(pos)}: position {p} does not follow {pos[-1]}")
        pos.append(p)
        tgt.append(t)
        rows.append(data[at + HEAD.size:at + size])
    return pos, tgt, rows


def write_trace(path: Path, n_vocab: int, tokens: list[int], rows: list[bytes]) -> None:
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<qq", n_vocab, len(tokens)))
        f.write(struct.pack(f"<{len(tokens)}i", *tokens))
        for r in rows:
            f.write(r)


def read_trace(path: Path) -> tuple[int, list[int], list[list[float]]]:
    b = path.read_bytes()
    if len(b) < 24 or b[:8] != MAGIC:
        raise Refused(f"{path}: not a trace file (BGPUTR1)")
    n_vocab, steps = struct.unpack_from("<qq", b, 8)
    if n_vocab < 1 or steps < 0 or len(b) != 24 + 4 * steps + 4 * n_vocab * steps:
        raise Refused(f"{path}: the header does not match the file's size")
    tokens = list(struct.unpack_from(f"<{steps}i", b, 24))
    at = 24 + 4 * steps
    rows = [list(struct.unpack_from(f"<{n_vocab}f", b, at + 4 * n_vocab * s)) for s in range(steps)]
    return n_vocab, tokens, rows


def check_stream(ids: list[int], first: int, pos: list[int], tgt: list[int]) -> None:
    """The rows are the stream's: they start at `first`, and every target is the stream's next id."""
    if pos[0] != first:
        raise Refused(f"the rows start at position {pos[0]}, not at --first {first}")
    for p, t in zip(pos, tgt):
        follows = ids[p + 1] if p + 1 < len(ids) else "past its end"
        if follows != t:
            raise Refused(f"position {p}: target {t} is not the stream's next id {follows}")


def cmd_rows(a: argparse.Namespace) -> None:
    pos, tgt, rows = read_rows(Path(a.rows), a.n_vocab)
    if a.tokens_file is not None or a.first is not None:
        if a.tokens_file is None or a.first is None:
            raise Refused("--tokens-file and --first go together")
        check_stream(read_ids(Path(a.tokens_file)), a.first, pos, tgt)
    write_trace(Path(a.out), a.n_vocab, tgt, rows)
    print(f"{len(rows)} steps (positions {pos[0]}..{pos[-1]}), vocabulary {a.n_vocab}, written to {a.out}")


def cmd_normalize(a: argparse.Namespace) -> None:
    n_vocab, tokens, rows = read_trace(Path(a.trace))
    out = []
    for r in rows:
        m = max(r)
        lse = m + math.log(math.fsum(math.exp(x - m) for x in r))
        out.append(struct.pack(f"<{n_vocab}f", *[x - lse for x in r]))
    write_trace(Path(a.out), n_vocab, tokens, out)
    print(f"{len(rows)} steps normalized to log probabilities, written to {a.out}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows", help="score rows (--ppl-out) to a trace")
    r.add_argument("rows")
    r.add_argument("--n-vocab", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--tokens-file")
    r.add_argument("--first", type=int)
    n = sub.add_parser("normalize", help="a trace's rows as log probabilities")
    n.add_argument("trace")
    n.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        cmd_rows(a) if a.cmd == "rows" else cmd_normalize(a)
    except (Refused, OSError, ValueError) as e:
        print(f"score_trace: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
