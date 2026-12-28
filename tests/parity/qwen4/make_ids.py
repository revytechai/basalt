#!/usr/bin/env python3
"""Turns the fixture texts of this directory into token-id files with the model's own BPE (the tiktoken.model of the Qwen4-35B-A3B checkpoint).

  make_ids.py TIKTOKEN_MODEL [--check]

Writes NAME.ids (comma-separated ids, one line) beside each NAME.txt: the four natural-text prompts (prose, code, list, qa) are cut to PROMPT_LEN + STEPS ids, the held-out
text (heldout.txt, prose written for this fixture so that no model has seen it: a memorised famous text scores a perplexity near 1, which cannot discriminate) keeps all its ids. With --check it rewrites nothing and exits 1 when a committed
file differs from what the text and the model's ranks give. No special tokens are added (no BOS, no chat template). The pre-tokenising pattern is the checkpoint's
(tokenization_qwen4.py pat_str) in Python's `re` for ASCII text: a letter is [^\\W\\d_], a digit \\d; the texts are ASCII, so the two agree.
"""
import base64, re, sys
from pathlib import Path

PROMPT_LEN, STEPS = 64, 64
PATTERN = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:[^\r\n\w]|_)?[^\W\d_]+"
    r"|\d"
    r"| ?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+")


def load_ranks(path):
    ranks = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            tok, rank = line.split()
            ranks[base64.b64decode(tok)] = int(rank)
    return ranks


def bpe(piece, ranks):
    parts = [bytes([b]) for b in piece]
    while len(parts) > 1:
        best, at = None, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):
                best, at = r, i
        if best is None:
            break
        parts[at:at + 2] = [parts[at] + parts[at + 1]]
    return [ranks[p] for p in parts]


def encode(text, ranks):
    ids = []
    for m in PATTERN.finditer(text):
        piece = m.group(0).encode()
        r = ranks.get(piece)
        ids.extend([r] if r is not None else bpe(piece, ranks))
    return ids


def main():
    here = Path(__file__).resolve().parent
    ranks = load_ranks(sys.argv[1])
    check = "--check" in sys.argv
    bad = 0
    for name in ("prose", "code", "list", "qa", "heldout"):
        ids = encode((here / (name + ".txt")).read_text(), ranks)
        if name != "heldout":
            if len(ids) < PROMPT_LEN + STEPS + 1:
                print(f"{name}: only {len(ids)} ids, need {PROMPT_LEN + STEPS + 1}")
                return 1
            ids = ids[:PROMPT_LEN + STEPS + 1]   # the prompt, the 64 targets, and the token the last row predicts is not needed: PROMPT_LEN + STEPS ids score STEPS rows
            ids = ids[:PROMPT_LEN + STEPS]
        text = ",".join(map(str, ids)) + "\n"
        out = here / (name + ".ids")
        if check:
            if not out.exists() or out.read_text() != text:
                print(f"{name}.ids differs from the text and the ranks")
                bad = 1
        else:
            out.write_text(text)
            print(f"{name}: {len(ids)} ids")
    return bad


sys.exit(main())
