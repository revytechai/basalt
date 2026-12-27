"""data/vulkan-flags.toml: what a start of Qwen4-35B-A3B on a backend other than CUDA does with each engine flag, read and checked against data/flags.toml, and the
C++ table made from it (src/program/cli/backend_flags.inc)."""
from __future__ import annotations

import tomllib
from pathlib import Path

MODEL = "qwen4exp"
CLASSES = ("honoured", "harmless", "refused")
CHECKS = ("kv", "gpu")


def load(root: Path) -> list[dict]:
    with open(root / "data" / "vulkan-flags.toml", "rb") as f:
        return tomllib.load(f).get("group", [])


def engine_flags(table: dict) -> set[str]:
    """The engine flags Qwen4 takes: those of every model and those that list it."""
    out = set()
    for name, entry in table["engine"].items():
        models = entry.get("flag", {}).get("models")
        if not models or MODEL in models:
            out.add(name)
    return out


def group_problems(where: str, g: dict) -> list[str]:
    """What is wrong with one group's own fields."""
    out = []
    kind = g.get("class")
    if kind not in CLASSES:
        out.append(f"{where}: class {kind!r} is not one of {', '.join(CLASSES)}")
    if kind in ("harmless", "refused") and not g.get("why"):
        out.append(f"{where}: a {kind} flag needs `why`, the line the start prints")
    if kind == "honoured" and not g.get("how"):
        out.append(f"{where}: an honoured flag needs `how`")
    if g.get("check") not in (None, *CHECKS):
        out.append(f"{where}: check {g.get('check')!r} is not one of {', '.join(CHECKS)}")
    return out


def problems(table: dict, root: Path) -> list[str]:
    out = []
    seen: dict[str, int] = {}
    for i, g in enumerate(load(root), start=1):
        where = f"data/vulkan-flags.toml group {i}"
        out += group_problems(where, g)
        for flag in g.get("flags", []):
            if flag in seen:
                out.append(f"{where}: {flag} is also in group {seen[flag]}")
            seen[flag] = i
    known = engine_flags(table)
    for flag in sorted(known - set(seen)):
        out.append(f"data/vulkan-flags.toml: --{flag} is a flag of the engine and has no class: say what a start on another backend does with it (honoured, harmless or refused)")
    for flag in sorted(set(seen) - known):
        out.append(f"data/vulkan-flags.toml: {flag} is in group {seen[flag]} but is not an engine flag of {MODEL}")
    return out


def _c(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def flag_rows(root: Path) -> str:
    """src/program/cli/backend_flags.inc: one BASALT_VK_FLAG(name, class, check, text) a flag, in the file's order."""
    lines = ["// src/program/cli/backend_flags.inc - written by tools/flags/gen.py from data/vulkan-flags.toml; do not edit.",
             "// BASALT_VK_FLAG(flag, class, check, text): `text` is the notice (harmless), the reason (refused) or where it is read (honoured)."]
    for g in load(root):
        cls = g["class"].capitalize()
        check = (g.get("check") or "none").capitalize()
        text = g.get("why") or g.get("how") or ""
        for flag in g["flags"]:
            lines.append(f"BASALT_VK_FLAG({_c('--' + flag)}, {cls}, {check}, {_c(text)})")
    return "\n".join(lines) + "\n"
