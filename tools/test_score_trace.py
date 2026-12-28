#!/usr/bin/env python3
"""Host test of tools/score_trace.py (#2901): the engine's teacher-forced score rows (`GEN .. score=N score_top=0`, written
to --ppl-out) become a BGPUTR1 trace that model_run --compare-traces and --teacher read.

  python3 tools/test_score_trace.py            the converter alone
  MODEL_RUN=build/model_run python3 ...        and model_run reads what it writes (the C++ reader, tests/offload/trace_compare.hpp)
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score_trace  # noqa: E402

V = 7


def score_rows(rows: list[tuple[int, int, list[float]]]) -> bytes:
    """The engine's binary score rows: int64 position, int32 target, n_vocab float32 log probabilities (ppl_gate.hpp)."""
    out = b""
    for pos, tgt, lp in rows:
        out += struct.pack("<qi", pos, tgt) + struct.pack(f"<{len(lp)}f", *lp)
    return out


def logprobs(logits: list[float]) -> list[float]:
    m = max(logits)
    lse = m + math.log(sum(math.exp(x - m) for x in logits))
    return [x - lse for x in logits]


def read_trace(path: Path) -> tuple[int, list[int], list[list[float]]]:
    b = path.read_bytes()
    assert b[:8] == b"BGPUTR1\0", b[:8]
    n_vocab, steps = struct.unpack_from("<qq", b, 8)
    tokens = list(struct.unpack_from(f"<{steps}i", b, 24))
    at = 24 + 4 * steps
    rows = [list(struct.unpack_from(f"<{n_vocab}f", b, at + 4 * n_vocab * s)) for s in range(steps)]
    assert len(b) == at + 4 * n_vocab * steps
    return n_vocab, tokens, rows


class ScoreTrace(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="score-trace-", dir=os.environ.get("TMPDIR")))
        # a stream of 8 ids, scored from position 3: rows 3..6 predict ids[4..7]
        self.ids = [5, 1, 4, 2, 6, 0, 3, 1]
        self.first = 3
        self.rows = []
        for i, pos in enumerate(range(self.first, len(self.ids) - 1)):
            lg = [0.25 * ((v * 3 + i) % V) - 0.5 for v in range(V)]
            self.rows.append((pos, self.ids[pos + 1], logprobs(lg)))
        self.scores = self.dir / "rows.bin"
        self.scores.write_bytes(score_rows(self.rows))
        self.ids_file = self.dir / "ids.txt"
        self.ids_file.write_text(",".join(str(i) for i in self.ids))

    def convert(self, *extra: str) -> tuple[int, str]:
        out = self.dir / "t.trace"
        p = subprocess.run([sys.executable, str(HERE / "score_trace.py"), "rows", str(self.scores), "--n-vocab", str(V), "--out", str(out), *extra],
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def test_rows_become_a_trace(self):
        rc, text = self.convert("--tokens-file", str(self.ids_file), "--first", str(self.first))
        self.assertEqual(rc, 0, text)
        n_vocab, tokens, rows = read_trace(self.dir / "t.trace")
        self.assertEqual(n_vocab, V)
        # the trace's token i is the one fed after step i: the stream's next id, so a --teacher run reads the same text
        self.assertEqual(tokens, self.ids[self.first + 1:])
        for got, (_, _, lp) in zip(rows, self.rows):
            self.assertEqual(struct.pack(f"<{V}f", *got), struct.pack(f"<{V}f", *lp))   # the f32 bits, unchanged

    def test_refusals(self):
        # a file that is not whole rows
        self.scores.write_bytes(score_rows(self.rows)[:-3])
        rc, text = self.convert()
        self.assertEqual(rc, 2, text)
        self.assertIn("whole rows", text)
        # a gap in the positions
        self.scores.write_bytes(score_rows([self.rows[0], self.rows[2]]))
        rc, text = self.convert()
        self.assertEqual(rc, 2, text)
        self.assertIn("position", text)
        # targets that are not the stream's
        bad = [(p, (t + 1) % V, lp) for p, t, lp in self.rows]
        self.scores.write_bytes(score_rows(bad))
        rc, text = self.convert("--tokens-file", str(self.ids_file), "--first", str(self.first))
        self.assertEqual(rc, 2, text)
        self.assertIn("target", text)
        # rows that do not start at --first
        rc, text = self.convert("--tokens-file", str(self.ids_file), "--first", "2")
        self.assertEqual(rc, 2, text)

    def test_normalize_makes_logprobs(self):
        # a model_run trace holds raw logits; --normalize subtracts each row's log-sum-exp so both sides compare as log probabilities
        raw = self.dir / "raw.trace"
        logits = [[0.5 * v + s for v in range(V)] for s in range(3)]
        b = b"BGPUTR1\0" + struct.pack("<qq", V, 3) + struct.pack("<3i", 1, 2, 3)
        for row in logits:
            b += struct.pack(f"<{V}f", *row)
        raw.write_bytes(b)
        out = self.dir / "norm.trace"
        p = subprocess.run([sys.executable, str(HERE / "score_trace.py"), "normalize", str(raw), "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        _, tokens, rows = read_trace(out)
        self.assertEqual(tokens, [1, 2, 3])
        for got, row in zip(rows, logits):
            want = logprobs(row)
            self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 1e-6)
            self.assertLess(abs(sum(math.exp(x) for x in got) - 1.0), 1e-5)

    @unittest.skipUnless(os.environ.get("MODEL_RUN"), "MODEL_RUN not set: model_run is built with the Vulkan backend")
    def test_model_run_reads_it(self):
        rc, text = self.convert()
        self.assertEqual(rc, 0, text)
        t = str(self.dir / "t.trace")
        p = subprocess.run([os.environ["MODEL_RUN"], "--compare-traces", t, t], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn(f"{len(self.rows)} steps, {len(self.rows)} bitwise equal", p.stdout)


if __name__ == "__main__":
    unittest.main()
