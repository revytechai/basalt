#!/usr/bin/env python3
"""Transpose the named 2-D tensors of an existing .basalt pack in place, with a backup and an undo.

    transpose_tensors.py PACK --match REGEX --backup DIR [--dry-run]
    transpose_tensors.py PACK --undo DIR

A pack declares each tensor's shape as [columns, rows]: the loader reads the bytes as rows of columns elements,
so a shape of [3, 5] is five rows of three values. The bytes of a tensor in the wrong orientation are stored the
other way round, as columns rows of rows elements: for a shape of [3, 5], three rows of five values. This tool
writes them in the declared orientation, so the loader reads the matrix the bytes held, transposed. The declared
shape stays: the loader reads the bytes through the GGUF header's ne, and a section cannot grow in place.

The tensors are picked by a regular expression over the meta section's tensor table (name -> type, shape, offset in
its section); the whole name must match. Each picked tensor must be 2-D and BF16 or F32.

Before the pack is touched, the backup directory (new) gets the header, the meta and every picked tensor's bytes,
and the tool reads that backup back before it writes the first byte of the pack: a backup that cannot be read is
not a backup. --undo DIR puts every byte back. It refuses a pack this backup did not make (the backup names the
pack's header before and after the patch), and it restores a pack whose header an interrupted run left torn.

Everything the tool does with the pack goes through the pack's own file object, and everything it does with the
backup through the backup directory's handle, so a path that is replaced under the tool cannot redirect a write.
The pack is locked while it is patched, so two runs cannot start from different preimages. The bytes move in
chunks, so the memory does not grow with the pack.

The changed sections' SHA-256s are read from the file again and the header is rewritten, so the pack's source
identity (src/moe/pack_identity.hpp) moves with them: a warm copy of the old bytes is refused afterwards, as it
must be. One file only: a pack of parts is refused (join it first with tools/resplit.py).
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shlex
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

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
MANIFEST_VERSION = 2
# The backup's tensor files are numbered, never named after the tensor: two tensors can sanitize to the same name,
# and a tensor can be called "header".
TENSOR_FILE = "tensor-%04d.bin"
# The bytes moved at once.
CHUNK = 64 << 20
# How many tensor names a refusal lists before it says how many more there are.
NAMES_SHOWN = 20
# What a refusal says after it.
NO_CHANGE = "nothing was changed"
# What to do when the pattern picked a tensor the tool cannot copy.
NARROW = "narrow --match so it leaves this tensor out"
# The refusal for a run without a backup directory.
NO_BACKUP = f"a backup directory is needed (the backup argument); {NO_CHANGE}"
NO_BACKUP_CLI = f"--backup DIR is needed (or --dry-run to list what would change); {NO_CHANGE}"
# The tool's own path, so the command it prints runs from any directory.
TOOL = str(Path(__file__).resolve())


def _count(n: int, what: str) -> str:
    """The count and the noun: one tensor, two tensors."""
    return f"{n} {what}" if n == 1 else f"{n} {what}s"


def _sync(fd: int) -> None:
    """The file's bytes on the disk, not in the buffer."""
    os.fsync(fd)


def _read_at(fd: int, off: int, size: int) -> bytes:
    """The size bytes at off of the file object fd."""
    os.lseek(fd, off, os.SEEK_SET)
    out = bytearray()
    while len(out) < size:
        b = os.read(fd, min(CHUNK, size - len(out)))
        if not b:
            break
        out += b
    return bytes(out)


def _write_at(fd: int, off: int, data: bytes) -> None:
    """The data at off of the file object fd."""
    os.lseek(fd, off, os.SEEK_SET)
    left = data
    while left:
        n = os.write(fd, left)
        if n <= 0:
            raise OSError(errno.EIO, "the write made no progress")
        left = left[n:]


def _header_of(fd: int) -> dict:
    """The pack's header and its section table, read from the file object."""
    head = _read_at(fd, 0, MF.HEADER_BYTES)
    if len(head) < MF.HEADER_BYTES:
        raise ValueError("the pack is shorter than its header")
    magic, version, n, file_bytes, part, extra, _pad, pack_id = MF.HEADER.unpack_from(head, 0)
    if magic != MF.MAGIC:
        raise ValueError("the pack's header is not a .basalt header (it is damaged, or this is not a pack)")
    sections = {}
    for i in range(n):
        raw_name, off, size, digest, pt, _rest = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
        sections[raw_name.rstrip(b"\0").decode()] = {"offset": off, "bytes": size, "sha256": digest, "part": pt}
    return {"header": head, "version": version, "file_bytes": file_bytes, "part": part, "extra": extra,
            "pack_id": pack_id, "sections": sections}


def _meta_of(fd: int, sections: dict) -> tuple[bytes, dict]:
    """The meta section's bytes and what they say."""
    if "meta" not in sections:
        raise ValueError("the pack has no meta section")
    raw = _read_at(fd, sections["meta"]["offset"], sections["meta"]["bytes"])
    if len(raw) != sections["meta"]["bytes"]:
        raise ValueError("the pack ends inside its meta section")
    if hashlib.sha256(raw).digest() != sections["meta"]["sha256"]:
        raise ValueError("the pack's meta section does not match its hash; restore or rebuild the pack")
    return raw, json.loads(raw.decode("utf-8"))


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


def _plan(sections: dict, file_bytes: int, picked: list[tuple[str, dict]]) -> list[dict]:
    """What the tool does to each picked tensor: the section it lives in, where its bytes are in the pack and how
    many they are. Every range is checked against the section, against the file and against the others."""
    plan = [_plan_one(sections, file_bytes, name, entry) for name, entry in picked]
    _no_overlap(plan)
    return plan


def _plan_one(sections: dict, file_bytes: int, name: str, entry: dict) -> dict:
    """One picked tensor: the section it lives in, where its bytes are in the pack and how many they are. The range
    is checked against the section and against the pack."""
    section = entry.get("section", DEFAULT_SECTION)
    if section not in sections:
        raise ValueError(f"{name}: the pack has no section {section!r}; {NO_CHANGE}")
    if "offset" not in entry:
        raise ValueError(f"{name}: the meta has no 'offset'; restore or rebuild the pack; {NO_CHANGE}")
    shape = entry.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError(f"{name}: the meta has no usable 'shape'; restore or rebuild the pack; {NO_CHANGE}")
    cols, rows = (int(shape[0]), int(shape[1]))
    if cols <= 0 or rows <= 0:
        raise ValueError(f"{name}: a tensor of shape {shape}; every dimension must be positive; {NO_CHANGE}")
    size = cols * rows * ELEMENT[entry["type"]][1]
    if int(entry.get("bytes", size)) != size:
        raise ValueError(f"{name}: the meta says {entry['bytes']} bytes, its shape says {size}; {NO_CHANGE}")
    off = sections[section]["offset"] + int(entry["offset"])
    if off < sections[section]["offset"] or off + size > sections[section]["offset"] + sections[section]["bytes"]:
        raise ValueError(f"{name}: its bytes lie outside the {section} section; {NO_CHANGE}")
    if off + size > file_bytes:
        raise ValueError(f"{name}: its bytes lie outside the pack; {NO_CHANGE}")
    return {"name": name, "section": section, "offset": off, "bytes": size,
            "shape": [cols, rows], "type": entry["type"]}


def _no_overlap(plan: list[dict]) -> None:
    """Two tensors that cover the same bytes would each be written: refuse them."""
    ranges = sorted((rec["offset"], rec["offset"] + rec["bytes"], rec["name"]) for rec in plan)
    for (_a_start, a_end, a_name), (b_start, _b_end, b_name) in zip(ranges, ranges[1:]):
        if b_start < a_end:
            raise ValueError(f"{a_name} and {b_name}: the pack's meta gives them the same bytes; {NO_CHANGE}")


def _lock(fd: int) -> None:
    """The pack's exclusive lock: another run that patches the same pack is refused, not left to race this one."""
    try:
        import fcntl
    except ImportError:                       # not POSIX: no lock to take
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        if e.errno in (errno.EACCES, errno.EAGAIN):
            raise ValueError("another run is patching this pack; wait for it to finish") from e
        raise


def _open_backup(path: str) -> int:
    """The backup directory the tool makes, opened once: every file in it is read and written through this handle,
    so a path that is replaced under the tool cannot redirect a write."""
    if os.path.exists(path):
        raise ValueError(f"{path}: the backup path exists; use a new one; {NO_CHANGE}")
    os.makedirs(path, exist_ok=False)
    return os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))


def _write_backup_file(dirfd: int, name: str, data: bytes) -> None:
    """One file of the backup, written through the backup directory's handle."""
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dirfd)
    try:
        _write_at(fd, 0, data)
        _sync(fd)
    finally:
        os.close(fd)


def _copy_into_backup(dirfd: int, name: str, fd: int, off: int, size: int) -> None:
    """The size bytes at off of the pack, copied into the backup in chunks."""
    out = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dirfd)
    try:
        os.lseek(fd, off, os.SEEK_SET)
        left = size
        while left:
            b = os.read(fd, min(CHUNK, left))
            if not b:
                raise ValueError("the pack ends inside a tensor")
            os.write(out, b)
            left -= len(b)
        _sync(out)
    finally:
        os.close(out)


def _backup_name(name: str) -> str:
    """The name of a file of the backup: a plain name, so it cannot reach outside the backup."""
    if not name or os.sep in name or name in (".", ".."):
        raise ValueError(f"{name}: not the name of a file in the backup")
    return name


def _read_backup_file(dirfd: int, name: str) -> bytes:
    """One file of the backup, read through the backup directory's handle, without following a symlink."""
    fd = os.open(_backup_name(name), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dirfd)
    try:
        out = bytearray()
        while True:
            b = os.read(fd, CHUNK)
            if not b:
                break
            out += b
        return bytes(out)
    finally:
        os.close(fd)


def _digest_backup_file(dirfd: int, name: str) -> tuple[int, str]:
    """The size and the SHA-256 of one file of the backup, read in chunks."""
    fd = os.open(_backup_name(name), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dirfd)
    try:
        h = hashlib.sha256()
        size = 0
        while True:
            b = os.read(fd, CHUNK)
            if not b:
                break
            h.update(b)
            size += len(b)
        return size, h.hexdigest()
    finally:
        os.close(fd)


def _write_manifest(dirfd: int, manifest: dict) -> None:
    """The manifest, written last: a backup without one is not a backup."""
    _write_backup_file(dirfd, MANIFEST_NAME, json.dumps(manifest, indent=1).encode("utf-8"))


def _read_manifest(dirfd: int) -> dict:
    """The backup's manifest: a directory without one is not a backup."""
    try:
        raw = _read_backup_file(dirfd, MANIFEST_NAME)
    except FileNotFoundError as e:
        raise ValueError(f"not a backup directory (no {MANIFEST_NAME})") from e
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(f"manifest version {manifest.get('version')}; this tool reads version {MANIFEST_VERSION}")
    return manifest


def _verify_backup(dirfd: int, manifest: dict) -> None:
    """The backup read back: every file it names must be there, of the size the manifest records, with the hash it
    records. A backup that fails this cannot undo anything, so the pack is not written."""
    for name, size, digest in [(HEADER_NAME, manifest["header_bytes"], manifest["header_sha256"]),
                               (META_NAME, manifest["meta_bytes"], manifest["meta_sha256"])]:
        got_size, got_digest = _digest_backup_file(dirfd, name)
        if got_size != size or got_digest != digest:
            raise ValueError(f"{name}: the backup does not hold what its manifest records")
    for rec in manifest["tensors"]:
        got_size, got_digest = _digest_backup_file(dirfd, rec["file"])
        if got_size != rec["bytes"] or got_digest != rec["sha256"]:
            raise ValueError(f"{rec['name']}: the backup does not hold the bytes its manifest records")


def _transposed(raw: bytes, rec: dict) -> bytes:
    """The bytes of a tensor read as (columns, rows) and written as their transpose: the tensor's own matrix, the
    other way round."""
    dtype = ELEMENT[rec["type"]][0]
    cols, rows = rec["shape"]
    a = np.frombuffer(raw, dtype=dtype).reshape(cols, rows)
    return np.ascontiguousarray(a.T).tobytes()


def _digest_after(fd: int, section: dict, recs: list[dict]) -> bytes:
    """The SHA-256 of a section's bytes after the patch: the section's bytes with the picked tensors replaced by
    their transposes, read in chunks."""
    h = hashlib.sha256()
    pos = section["offset"]
    end = pos + section["bytes"]
    for rec in sorted(recs, key=lambda r: r["offset"]):
        h.update(_read_at(fd, pos, rec["offset"] - pos))
        h.update(_transposed(_read_at(fd, rec["offset"], rec["bytes"]), rec))
        pos = rec["offset"] + rec["bytes"]
    h.update(_read_at(fd, pos, end - pos))
    return h.digest()


def _planned_header(fd: int, head: dict, plan: list[dict]) -> bytes:
    """The header the pack will have after the patch: the changed sections' digests computed from the bytes the
    patch will write, so the backup can name the pack's state after the patch."""
    by_section = {}
    for rec in plan:
        by_section.setdefault(rec["section"], []).append(rec)
    table = []
    for name, s in head["sections"].items():
        digest = _digest_after(fd, s, by_section[name]) if name in by_section else s["sha256"]
        table.append((name, s["part"], s["offset"], s["bytes"], digest))
    pack_id = head["pack_id"]
    if pack_id != b"\0" * 32:
        pack_id = MF.pack_id_of(table)
    return MF.build_header(head["part"], head["extra"], pack_id, head["file_bytes"], table, version=head["version"])


def _restore_tensor(fd: int, dirfd: int, rec: dict) -> None:
    """One tensor's bytes copied back from the backup, in chunks, so the memory does not grow with the tensor."""
    src = os.open(_backup_name(rec["file"]), os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dirfd)
    try:
        os.lseek(fd, rec["offset"], os.SEEK_SET)
        left = rec["bytes"]
        while left:
            b = os.read(src, min(CHUNK, left))
            if not b:
                raise ValueError(f"{rec['name']}: the backup holds fewer bytes than its manifest records")
            os.write(fd, b)
            left -= len(b)
    finally:
        os.close(src)


def _validate_records(manifest: dict, meta: dict) -> None:
    """Every record of the manifest against the backup's own meta: the ranges must lie inside the pack and not
    overlap, and the names, the shapes, the types and the offsets must agree."""
    _check_ranges(manifest)
    _check_against_meta(manifest, meta)


def _check_ranges(manifest: dict) -> None:
    """Every range of the manifest: inside the pack, and no two of them overlapping."""
    ranges = []
    for rec in manifest["tensors"]:
        name = rec["name"]
        if rec["bytes"] <= 0 or rec["offset"] < MF.HEADER_BYTES or rec["offset"] + rec["bytes"] > manifest["pack_bytes"]:
            raise ValueError(f"{name}: the backup's range lies outside the pack")
        ranges.append((rec["offset"], rec["offset"] + rec["bytes"], name))
    ranges.sort()
    for (_a_start, a_end, a_name), (b_start, _b_end, b_name) in zip(ranges, ranges[1:]):
        if b_start < a_end:
            raise ValueError(f"{a_name} and {b_name}: the backup's ranges overlap")


def _check_against_meta(manifest: dict, meta: dict) -> None:
    """Every record of the manifest against the meta the backup holds: the names, the shapes, the types and the
    offsets must agree."""
    tensors = meta.get("tensors") or {}
    sections = manifest["sections"]
    for rec in manifest["tensors"]:
        name = rec["name"]
        entry = tensors.get(name)
        if entry is None:
            raise ValueError(f"{name}: the backup's meta does not hold this tensor")
        if list(entry.get("shape") or []) != list(rec["shape"]) or entry.get("type") != rec["type"]:
            raise ValueError(f"{name}: the backup's meta disagrees with its manifest")
        if rec["section"] not in sections:
            raise ValueError(f"{name}: the backup does not record the section {rec['section']}")
        if sections[rec["section"]][0] + int(entry["offset"]) != rec["offset"]:
            raise ValueError(f"{name}: the backup's offset does not match its meta")


def _pack_state(fd: int) -> dict | None:
    """The pack's header and section table, or None when the header is not a pack's (a torn header)."""
    try:
        return _header_of(fd)
    except ValueError:
        return None


def write_at(fd: int, off: int, data: bytes) -> None:
    """The data at off of the pack: the one place the tool writes into the pack."""
    _write_at(fd, off, data)


def _say(lines: list[str]) -> None:
    """The outcome on stdout; when the output fails (a closed pipe), on stderr instead: the pack is already patched,
    so the run still succeeded."""
    try:
        for line in lines:
            print(line)
        sys.stdout.flush()
    except (OSError, ValueError) as e:
        for line in lines:
            print(f"transpose_tensors: {line}", file=sys.stderr)
        print(f"transpose_tensors: the output failed ({e}); the pack was patched anyway", file=sys.stderr)


def transpose(path: str, pattern: str, backup: str | None, dry_run: bool = False) -> list[str]:
    """Transposes the picked tensors of the pack at path in place, with the backup in the directory backup; returns
    the names of the tensors it transposed. A dry run changes nothing."""
    if not dry_run and not backup:
        raise ValueError(NO_BACKUP)
    fd = os.open(path, os.O_RDWR)
    try:
        _lock(fd)
        head = _header_of(fd)
        if head["extra"]:
            raise ValueError("a pack of parts is not read by this tool; join it first (tools/resplit.py); "
                             f"{NO_CHANGE}")
        meta_raw, meta = _meta_of(fd, head["sections"])
        picked = _picked(meta, pattern)
        plan = _plan(head["sections"], head["file_bytes"], picked)
        if dry_run:
            for rec in plan:
                print(f"{rec['name']}: {rec['type']} shape [columns={rec['shape'][0]}, rows={rec['shape'][1]}] "
                      f"in {rec['section']}")
            print(f"dry run: {_count(len(plan), 'tensor')} would be transposed; {NO_CHANGE}")
            sys.stdout.flush()
            return [rec["name"] for rec in plan]
        print(f"{_count(len(plan), 'tensor')} to transpose in "
              f"{', '.join(sorted({rec['section'] for rec in plan}))}")
        sys.stdout.flush()                 # the caller sees this before the pack is touched
        after = _planned_header(fd, head, plan)
        manifest = _write_backup(fd, backup, head, meta_raw, plan, after)
        _patch(fd, backup, plan, head, after)
    finally:
        os.close(fd)
    _outcome(path, backup, plan, manifest)
    return [rec["name"] for rec in plan]


def _write_backup(fd: int, backup: str, head: dict, meta_raw: bytes, plan: list[dict], after: bytes) -> dict:
    """The backup directory: the header, the meta, every picked tensor's bytes and the manifest that names them.
    It is read back before the caller writes the pack."""
    dirfd = _open_backup(backup)
    try:
        _write_backup_file(dirfd, HEADER_NAME, head["header"])
        _write_backup_file(dirfd, META_NAME, meta_raw)
        for i, rec in enumerate(plan):
            rec["file"] = TENSOR_FILE % i
            rec["sha256"] = hashlib.sha256(_read_at(fd, rec["offset"], rec["bytes"])).hexdigest()
            _copy_into_backup(dirfd, rec["file"], fd, rec["offset"], rec["bytes"])
        manifest = {"version": MANIFEST_VERSION, "pack_bytes": head["file_bytes"],
                    "header_bytes": len(head["header"]),
                    "header_sha256": hashlib.sha256(head["header"]).hexdigest(),
                    "header_after_sha256": hashlib.sha256(after).hexdigest(),
                    "meta_bytes": len(meta_raw),
                    "meta_sha256": hashlib.sha256(meta_raw).hexdigest(),
                    "sections": {name: [s["offset"], s["bytes"]] for name, s in head["sections"].items()},
                    "tensors": [{k: rec[k] for k in ("name", "section", "offset", "bytes", "shape", "type",
                                                     "file", "sha256")} for rec in plan]}
        _write_manifest(dirfd, manifest)
        _verify_backup(dirfd, manifest)
    except (OSError, ValueError) as e:
        raise ValueError(f"{e}; the pack was not changed, but the backup in {backup} is partial: remove it, or "
                         f"choose another path, before trying again") from e
    finally:
        os.close(dirfd)
    print(f"backup in {backup}: the header, the meta and {_count(len(plan), 'tensor')}")
    return manifest


def _outcome(path: str, backup: str, plan: list[dict], manifest: dict) -> None:
    """What the run did, and what to do about the warm copy of the old bytes (only when the pack's identity moved)."""
    lines = [f"{_count(len(plan), 'tensor')} transposed"]
    if manifest["header_sha256"] != manifest["header_after_sha256"]:
        lines.append("a warm copy of the old bytes is refused from now on: remove the copy beside the pack")
        lines.append("(this build has no command that writes one; the engine runs without a warm tier until it does)")
    lines.append(f"to undo: {shlex.join(['python3', TOOL, path, '--undo', backup])}")
    _say(lines)


def _patch(fd: int, backup: str, plan: list[dict], head: dict, after: bytes) -> None:
    """The tensors written and the header rewritten; a failure restores the pack from the backup."""
    written = []
    try:
        for rec in plan:
            raw = _read_at(fd, rec["offset"], rec["bytes"])
            written.append(rec)
            write_at(fd, rec["offset"], _transposed(raw, rec))
        _sync(fd)
        _write_at(fd, 0, after)
        _sync(fd)
    except BaseException as e:
        try:
            _restore(fd, backup, written, head)
        except OSError as restore_error:
            e.add_note(f"the pack was NOT restored from {backup}: {restore_error}; restore it from that backup "
                       f"before using it")
        else:
            e.add_note(f"the pack was restored from {backup}; it is byte for byte what it was")
        raise


def _restore(fd: int, backup: str, written: list[dict], head: dict) -> None:
    """The pack's bytes as they were: the written tensors' original bytes and the original header."""
    dirfd = os.open(backup, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        manifest = _read_manifest(dirfd)
        by_name = {rec["name"]: rec for rec in manifest["tensors"]}
        for rec in written:
            _restore_tensor(fd, dirfd, by_name[rec["name"]])
        _write_at(fd, 0, head["header"])
        _sync(fd)
    finally:
        os.close(dirfd)


def undo(path: str, backup: str) -> None:
    """Restores the pack at path from a backup directory: every picked tensor's bytes, the meta and the header, so
    the pack is byte for byte what it was. A pack this backup did not make is refused."""
    fd = os.open(path, os.O_RDWR)
    try:
        _lock(fd)
        dirfd = _open_backup_dir(backup)
        try:
            manifest = _read_manifest(dirfd)
            meta = json.loads(_read_backup_file(dirfd, META_NAME).decode("utf-8"))
            _validate_records(manifest, meta)
            _verify_backup(dirfd, manifest)
            _restore_pack(fd, dirfd, manifest)
        finally:
            os.close(dirfd)
    finally:
        os.close(fd)


def _open_backup_dir(path: str) -> int:
    """The backup directory, opened for reading: a path that is not one is refused."""
    if not os.path.isdir(path):
        raise ValueError(f"{path}: does not exist or is not a directory; use the DIR you gave --backup")
    return os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))


def _tensor_state(fd: int, dirfd: int, rec: dict) -> str:
    """Whether the pack still holds a tensor's original bytes, its transpose, or something else."""
    original = _read_backup_file(dirfd, rec["file"])
    current = _read_at(fd, rec["offset"], rec["bytes"])
    if current == original:
        return "original"
    if current == _transposed(original, rec):
        return "transposed"
    return "changed"


def _restore_pack(fd: int, dirfd: int, manifest: dict) -> None:
    """The pack put back from the backup, after the backup and the pack have been checked against each other."""
    state = _pack_state(fd)
    current = hashlib.sha256(state["header"]).hexdigest() if state is not None else None
    if current is not None and current not in (manifest["header_sha256"], manifest["header_after_sha256"]):
        raise ValueError("this backup does not belong to this pack: the pack's header is neither the one before the "
                         "transpose nor the one after it; nothing was changed")
    states = [_tensor_state(fd, dirfd, rec) for rec in manifest["tensors"]]
    if "changed" in states:
        raise ValueError("this pack was changed after the transpose; this backup cannot overwrite those changes: "
                         "keep this pack and restore a clean copy from the source before using it; nothing was "
                         "changed")
    if current == manifest["header_sha256"] and all(s == "original" for s in states):
        print("this pack was not transposed by this backup; there is nothing to undo")
        sys.stdout.flush()
        return
    for rec in manifest["tensors"]:
        _restore_tensor(fd, dirfd, rec)
    _write_at(fd, manifest["sections"]["meta"][0], _read_backup_file(dirfd, META_NAME))
    _write_at(fd, 0, _read_backup_file(dirfd, HEADER_NAME))
    _sync(fd)
    print(f"restored {_count(len(manifest['tensors']), 'tensor')}, the meta and the header from the backup")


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
        for note in getattr(e, "__notes__", []):
            print(f"transpose_tensors: {note}", file=sys.stderr)
        print(f"transpose_tensors: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
