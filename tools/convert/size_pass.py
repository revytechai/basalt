"""The size pass every converter shares: the sizes of a pack's sections against the size of one part.

A section is never split across parts, so a section one part cannot hold is refused before it is written. The writer
does that for every family (tools/model_file.py's ModelWriter); this module is the plan and the report around it:
`check_part_limit` says which section does not fit, `print_size_plan` prints the sizes.

Nothing here is model-specific: the sizes are (name, bytes) pairs, as the writer records them. The sizes of a family
come from its own plan (checkpoint_ergo.size_plan) or from the writer itself, in a size pass.
"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import ModelWriter, part_bytes_for, part_refusal  # noqa: E402


class SizePass:
    """One size pass: the writer that records the sections' sizes, and the plan those sizes make.

    convert.py creates it, hands it to the builder it runs, and reads the plan from it afterwards. Nothing about a
    size pass is kept in a module global, so two passes in one process cannot see each other, and a real write
    after a size pass is a real write."""

    def __init__(self, limit: int):
        """`limit`: the bytes one part may hold (--max-part-gb): a section bigger than this is refused."""
        self.limit = limit
        self.writer: ModelWriter | None = None

    def record(self, writer: ModelWriter) -> None:
        """The sizes-only writer of this pass (stage_pack creates it and hands it over)."""
        self.writer = writer

    @property
    def sizes(self) -> list[tuple[str, int]]:
        """The sections and their bytes, as the writer recorded them."""
        return self.writer.sizes if self.writer is not None else []

    @property
    def unknown(self) -> list[str]:
        """The sections whose size a size pass cannot know without reading the checkpoint."""
        return self.writer.unknown if self.writer is not None else []

    def empty(self) -> bool:
        """True when the pass recorded no section, of known size or not."""
        return not self.sizes and not self.unknown

    def refusal(self) -> str | None:
        """The refusal for the first section a part of `limit` bytes cannot hold; None when they all fit. A pass that
        recorded no section at all is refused too: it checked nothing, so it must not read as a fit."""
        if self.empty():
            return ("size plan: no sections recorded, so nothing was checked and this is not a fit; check that --checkpoint "
                    "is the model directory and that its config.json names the model family you expect; if both are right, "
                    "report it as a converter bug, with the config.json model_type")
        return check_part_limit(self.sizes, self.limit)


def check_part_limit(sizes: list[tuple[str, int]], limit: int) -> str | None:
    """The refusal for the first section a part of `limit` bytes cannot hold (a section is never split across parts),
    with the --max-part-gb that would hold it; None when all fit."""
    for name, size in sizes:
        need = part_bytes_for(size)
        if need > limit:
            return part_refusal(name, size, limit)
    return None


def large_sections(sizes: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """The sections a size plan reports: those a tenth of the largest one or more (the rest cannot fill a part)."""
    if not sizes:
        return []
    top = max(s for _, s in sizes)
    return [(n, s) for n, s in sizes if s * 10 >= top]


def print_size_plan(sizes: list[tuple[str, int]], limit: int, refusal: str | None, unknown=()) -> None:
    """The dry run's report: each large section's size, then whether they fit a part of `limit` bytes. A section whose
    size is not known (`unknown`) was not checked, so no "fit" verdict is given while there is one."""
    for n, size in sizes:
        print(f"size plan: {n:<10} {size} bytes ({size / 1e9:.3f} GB)")
    if unknown and not refusal:
        print(f"size plan: not checked: {', '.join(unknown)} (its size is known only after reading the checkpoint; "
              "a real conversion checks it as it writes it)")
        return
    if not refusal:
        print(f"size plan: the large sections ({', '.join(n for n, _ in sizes)}) fit --max-part-gb {limit / 1e9:g}")
