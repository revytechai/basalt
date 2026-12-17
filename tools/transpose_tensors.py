#!/usr/bin/env python3
"""Transpose the named 2-D tensors of an existing .basalt pack in place, with a backup and an undo.

    transpose_tensors.py PACK --match REGEX --backup DIR [--dry-run]
    transpose_tensors.py PACK --undo DIR

A pack declares each tensor's shape as [columns, rows]: the loader reads the bytes as rows of columns elements, so
a shape of [3, 5] is five rows of three values. The bytes of a tensor in the wrong orientation are stored the other
way round, as columns rows of rows elements: for a shape of [3, 5], three rows of five values. This tool rewrites
them as five rows of three, the orientation the shape declares, and leaves the shape alone, so the loader reads the
matrix the bytes held, transposed. The declared shape stays because the loader reads the bytes through the GGUF
header's ne, and a section cannot grow in place.

The tensors are picked by a regular expression over the meta section's tensor table (name -> type, shape, offset in
its section); the whole name must match. Each picked tensor must be 2-D and BF16 or F32. Before anything changes,
the backup directory (new) gets the header, the meta and every picked tensor's bytes, so --undo puts every byte
back; a failure in the middle restores the pack from that backup.

The changed sections' SHA-256s are read from the file again and the header is rewritten, so the pack's source
identity (src/moe/pack_identity.hpp) moves with them: a warm copy of the old bytes is refused afterwards, as it
must be. One file only: a pack of parts is refused (join it first with tools/resplit.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

# The pack format's reader and writer, from this tool's own directory (tools/), so the tool runs from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent))
MF = import_module("model_file")

# The element types a transpose copies: the bytes move, they are never read as numbers.
ELEMENT = {"BF16": ("<u2", 2), "F32": ("<u4", 4)}
# The section a tensor lives in when its meta entry does not name one.
DEFAULT_SECTION = "gguf"
# What the backup directory holds.
HEADER_NAME = "header.bin"
META_NAME = "meta.bin"
MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
# What a refusal says after it: nothing was changed.
NO_CHANGE = "nothing was changed"
# The refusal for a run without a backup directory.
NO_BACKUP = f"a backup directory is needed (the backup argument); {NO_CHANGE}"
# The same, for the command line.
NO_BACKUP_CLI = f"--backup DIR is needed (or --dry-run to list what would change); {NO_CHANGE}"
# What to do when the pattern picked a tensor the tool cannot copy.
NARROW = "narrow --match so it leaves this tensor out"
# How many tensor names a refusal lists before it says how many more there are.
NAMES_SHOWN = 20
# The tool's own path, so the command it prints runs from any directory.
TOOL = str(Path(__file__).resolve())


def _count(n: int, what: str) -> str:
    """The count and the noun: one tensor, two tensors."""
    return f"{n} {what}" if n == 1 else f"{n} {what}s"


def _sync(f) -> None:
    """The file's bytes on the disk, not in the buffer."""
    f.flush()
    os.fsync(f.fileno())


def write_at(f, off: int, data: bytes) -> None:
    """Writes data at off in f: the one place the tool writes bytes into a pack."""
    f.seek(off)
    f.write(data)


def _digest(f, off: int, size: int) -> bytes:
    """The SHA-256 of the size bytes at off of f."""
    h = hashlib.sha256()
    f.seek(off)
    left = size
    while left:
        b = f.read(min(MF.COPY_CHUNK, left))
        if not b:
            raise ValueError("the pack ends inside a section")
        h.update(b)
        left -= len(b)
    return h.digest()


def _picked(meta: dict, pattern: str) -> list[tuple[str, dict]]:
    """(name, entry) of every tensor of the pack whose name matches the pattern, in name order; refuses a tensor
    a transpose cannot copy."""
    try:
        rx = re.compile(pattern)
    except re.error as e:
        raise ValueError(f"{pattern!r} is not a regular expression: {e}") from e
    tensors = meta.get("tensors") or {}
    picked = []
    for name in sorted(tensors):
        if not rx.fullmatch(name):
            continue
        entry = tensors[name]
        if entry.get("type") not in ELEMENT:
            raise ValueError(f"{name}: a {entry.get('type')} tensor; only BF16 or F32; {NO_CHANGE}: {NARROW}")
        if "shape" not in entry:
            raise ValueError(f"{name}: the meta has no 'shape'; restore or rebuild the pack; {NO_CHANGE}")
        shape = entry.get("shape") or []
        if len(shape) != 2:
            raise ValueError(f"{name}: a tensor of shape {shape}; only a 2-D tensor can be transposed; "
                             f"{NO_CHANGE}: {NARROW}")
        picked.append((name, entry))
    if not picked:
        names = sorted(tensors)
        shown = names[:NAMES_SHOWN]
        more = f"\n  ... and {len(names) - len(shown)} more" if len(names) > len(shown) else ""
        raise ValueError(f"no tensor of the pack matches {pattern!r} (the pattern must match the whole name, so put "
                         f".* around the part you mean); {NO_CHANGE}. The pack has {_count(len(names), 'tensor')}:\n"
                         + "\n".join(f"  {n}" for n in shown) + more)
    return picked


def _plan(m: MF.ModelFile, picked: list[tuple[str, dict]]) -> list[dict]:
    """What the tool does to each picked tensor: the section it lives in, where its bytes are in the file, how many
    elements it holds and the shape it declares."""
    plan = []
    for name, entry in picked:
        if "offset" not in entry:
            raise ValueError(f"{name}: the meta has no 'offset'; restore or rebuild the pack")
        section = entry.get("section", DEFAULT_SECTION)
        if section not in m.sections:
            raise ValueError(f"{name}: the pack has no section {section!r}")
        sec_off, sec_size = m.section(section)
        cols, rows = int(entry["shape"][0]), int(entry["shape"][1])
        size = cols * rows * ELEMENT[entry["type"]][1]
        if int(entry.get("bytes", size)) != size:
            raise ValueError(f"{name}: the meta says {entry['bytes']} bytes, its shape says {size}")
        off = sec_off + int(entry["offset"])
        if off < sec_off or off + size > sec_off + sec_size:
            raise ValueError(f"{name}: its bytes lie outside the {section} section")
        plan.append({"name": name, "section": section, "offset": off, "bytes": size,
                     "shape": [cols, rows], "type": entry["type"]})
    return plan


def _transposed(raw: bytes, rec: dict) -> bytes:
    """The bytes of a tensor read as (columns, rows) and written as their transpose: the tensor's own matrix, the
    other way round."""
    dtype = ELEMENT[rec["type"]][0]
    cols, rows = rec["shape"]
    a = np.frombuffer(raw, dtype=dtype).reshape(cols, rows)
    return np.ascontiguousarray(a.T).tobytes()


def _read_file(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _restore(f, backup: str, written: list[dict], head: bytes) -> None:
    """The pack's bytes as they were: the written tensors' original bytes and the original header."""
    for rec in written:
        write_at(f, rec["offset"], _read_file(os.path.join(backup, rec["file"])))
    write_at(f, 0, head)
    _sync(f)


def _rewrite_header(f, head: bytes, changed: set[str]) -> None:
    """The header with the digests of the changed sections read from the file again, and the pack's id when it has
    one: the pack's source identity is computed from those digests, so it moves with them."""
    _magic, version, n, file_bytes, part, extra, _pad, pack_id = MF.HEADER.unpack_from(head, 0)
    table = []
    for i in range(n):
        raw_name, off, size, digest, pt, _rest = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
        name = raw_name.rstrip(b"\0").decode()
        if name in changed:
            digest = _digest(f, off, size)
        table.append((name, pt, off, size, digest))
    if pack_id != b"\0" * 32:
        pack_id = MF.pack_id_of(table)
    write_at(f, 0, MF.build_header(part, extra, pack_id, file_bytes, table, version=version))
    _sync(f)


def _reserve(backup: str) -> str:
    """The backup directory the tool makes: the path normalized, the directory created (it fails when the path is
    taken), and the directory returned."""
    target = os.path.normpath(os.path.abspath(backup))
    try:
        os.makedirs(target, exist_ok=False)        # the tool's own directory: it fails if the path exists
    except FileExistsError:
        raise ValueError(f"{target}: the backup path exists; use a new one; {NO_CHANGE}") from None
    return target


def _write_backup(path: str, target: str, head: bytes, meta_raw: bytes, plan: list[dict], f) -> None:
    """The header, the meta and every picked tensor's bytes, and the manifest that names them. The manifest is
    written last, so a backup that is not complete is never usable."""
    try:
        with open(os.path.join(target, HEADER_NAME), "wb") as u:
            u.write(head)
            _sync(u)
        with open(os.path.join(target, META_NAME), "wb") as u:
            u.write(meta_raw)
            _sync(u)
        for rec in plan:
            f.seek(rec["offset"])
            raw = f.read(rec["bytes"])
            if len(raw) != rec["bytes"]:
                raise ValueError(f"{rec['name']}: the pack ends inside its bytes; {NO_CHANGE}; the backup directory "
                                 f"{target} holds a partial backup: remove it before trying again")
            rec["file"] = re.sub(r"[^A-Za-z0-9_.-]", "_", rec["name"]) + ".bin"
            rec["sha256"] = hashlib.sha256(raw).hexdigest()
            with open(os.path.join(target, rec["file"]), "wb") as u:
                u.write(raw)
                _sync(u)
        manifest = {"version": MANIFEST_VERSION, "pack": os.path.basename(path),
                    "pack_bytes": os.path.getsize(path),
                    "header_sha256": hashlib.sha256(head).hexdigest(),
                    "tensors": [{k: rec[k] for k in ("name", "section", "offset", "bytes", "shape", "type",
                                                     "file", "sha256")} for rec in plan]}
        with open(os.path.join(target, MANIFEST_NAME), "w") as u:
            json.dump(manifest, u, indent=1)
            _sync(u)
    except OSError as e:
        raise ValueError(f"{e}; the backup directory {target} holds a partial backup: remove it before trying again") from e


def _patch(f, backup: str, plan: list[dict], head: bytes) -> None:
    """The tensors written and the header rewritten; a failure restores the pack from the backup."""
    written = []
    try:
        for rec in plan:
            raw = _read_file(os.path.join(backup, rec["file"]))
            written.append(rec)
            write_at(f, rec["offset"], _transposed(raw, rec))
        _sync(f)
        _rewrite_header(f, head, {rec["section"] for rec in plan})
    except BaseException as e:
        try:
            _restore(f, backup, written, head)
        except OSError as restore_error:
            e.add_note(f"the pack was NOT restored from {backup}: {restore_error}; restore it from that backup "
                       f"before using it")
        else:
            e.add_note(f"the pack was restored from {backup}; it is byte for byte what it was")
        raise


def transpose(path: str, pattern: str, backup: str | None, dry_run: bool = False) -> list[str]:
    """Transposes the picked tensors of the pack at path in place, with the backup in the directory backup; returns
    the names of the tensors it transposed. A dry run changes nothing."""
    if not dry_run and not backup:
        raise ValueError(NO_BACKUP)
    try:
        m = MF.ModelFile(path, one_file=True)
    except ValueError as e:
        raise ValueError(f"{e}; {NO_CHANGE}") from e
    if not m.verify("meta"):
        raise ValueError(f"{path}: its meta section does not match its hash; {NO_CHANGE}")
    meta_raw = m.read("meta")
    meta = json.loads(meta_raw.decode("utf-8"))
    picked = _picked(meta, pattern)
    plan = _plan(m, picked)
    if dry_run:
        for rec in plan:
            print(f"{rec['name']}: {rec['type']} shape [columns={rec['shape'][0]}, rows={rec['shape'][1]}] "
                  f"in {rec['section']}")
        print(f"dry run: {_count(len(plan), 'tensor')} would be transposed; nothing was changed")
        return [rec["name"] for rec in plan]
    if os.path.exists(backup):
        raise ValueError(f"{backup}: the backup path exists; use a new one; {NO_CHANGE}")
    target = _reserve(backup)          # the directory is taken before anything is printed
    try:
        print(f"{_count(len(plan), 'tensor')} to transpose in "
              f"{', '.join(sorted({rec['section'] for rec in plan}))}")
    except BaseException as e:
        try:
            os.rmdir(target)          # the tool made it and nothing is in it
        except OSError as cleanup_error:
            e.add_note(f"the backup directory {target} could not be removed: {cleanup_error}")
        raise
    with open(path, "r+b") as f:
        head = f.read(MF.HEADER_BYTES)
        _write_backup(path, target, head, meta_raw, plan, f)
        print(f"backup in {target}: the header, the meta and {_count(len(plan), 'tensor')}")
        _patch(f, target, plan, head)
    print(f"{_count(len(plan), 'tensor')} transposed")
    print("a warm copy of the old bytes is refused from now on")
    print("rebuild it (the engine's copy of this pack's experts, a file beside the pack) or discard it")
    print("an undo makes the old copy valid again, as long as the pack is not changed since")
    print(f"to undo: python3 {shlex.quote(TOOL)} {shlex.quote(path)} --undo {shlex.quote(target)}")
    return [rec["name"] for rec in plan]


def undo(path: str, backup: str) -> None:
    """Restores the pack at path from a backup directory: every picked tensor's bytes, the meta and the header, so
    the pack is byte for byte what it was."""
    if not os.path.exists(backup):
        raise ValueError(f"{backup}: does not exist; use the DIR you gave --backup")
    if not os.path.isdir(backup):
        raise ValueError(f"{backup}: is not a directory; use the DIR you gave --backup")
    backup = os.path.normpath(os.path.abspath(backup))
    manifest_path = os.path.join(backup, MANIFEST_NAME)
    if not os.path.isfile(manifest_path):
        raise ValueError(f"{backup}: not a backup directory (no {MANIFEST_NAME}); use the DIR you gave --backup")
    with open(manifest_path) as u:
        manifest = json.load(u)
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(f"{backup}: manifest version {manifest.get('version')}; this tool reads version "
                         f"{MANIFEST_VERSION}")
    head = _read_file(os.path.join(backup, HEADER_NAME))
    meta_raw = _read_file(os.path.join(backup, META_NAME))
    if hashlib.sha256(head).hexdigest() != manifest.get("header_sha256"):
        raise ValueError(f"{backup}: the header it holds does not match its manifest")
    if os.path.getsize(path) != manifest.get("pack_bytes"):
        raise ValueError(f"{backup}: the backup is of a pack of {manifest.get('pack_bytes')} bytes, this one has "
                         f"{os.path.getsize(path)}")
    m = MF.ModelFile(path, one_file=True)
    meta_off, meta_size = m.section("meta")
    if len(meta_raw) != meta_size:
        raise ValueError(f"{backup}: the meta it holds is not the pack's meta")
    restored = []
    for rec in manifest["tensors"]:
        raw = _read_file(os.path.join(backup, rec["file"]))
        if hashlib.sha256(raw).hexdigest() != rec["sha256"]:
            raise ValueError(f"{backup}: {rec['file']} does not match the manifest; the pack was not changed")
        restored.append((rec, raw))
    with open(path, "r+b") as f:
        for rec, raw in restored:
            write_at(f, rec["offset"], raw)
        write_at(f, meta_off, meta_raw)
        write_at(f, 0, head)
        _sync(f)
    print(f"restored {_count(len(restored), 'tensor')}, the meta and the header from {backup}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", help="the .basalt pack to patch (one file, not parts)")
    ap.add_argument("--match", metavar="REGEX", help="a regular expression over the tensor names; the whole name "
                                                     "must match it")
    ap.add_argument("--backup", metavar="DIR", help="a new directory for the backup: the header, the meta and the "
                                                    "picked tensors")
    ap.add_argument("--dry-run", action="store_true", help="list the tensors that would be transposed and change "
                                                           "nothing")
    ap.add_argument("--undo", metavar="DIR", help="restore the pack from a backup directory")
    a = ap.parse_args(argv)
    try:
        if a.undo:
            if a.dry_run:
                ap.error("--undo cannot be combined with --dry-run")
            if a.match or a.backup:
                ap.error("--undo takes no --match or --backup")
            undo(a.pack, a.undo)
        else:
            if not a.match:
                ap.error("--match REGEX is needed")
            if not a.backup and not a.dry_run:
                ap.error(NO_BACKUP_CLI)
            transpose(a.pack, a.match, a.backup, a.dry_run)
    except (ValueError, OSError, KeyError) as e:
        print(f"transpose_tensors: {e}", file=sys.stderr)
        for note in getattr(e, "__notes__", []):
            print(f"transpose_tensors: {note}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
