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

Pack I/O uses the locked file descriptor. Backup I/O uses the opened backup directory. Undo verifies and restores
tensors in chunks.

The rewritten header records the SHA-256s of the transposed sections. If a digest changes, the pack's source
identity (src/moe/pack_identity.hpp) changes and the engine refuses a warm copy of the old bytes. One file only: a pack of parts is refused (join it first with tools/resplit.py).
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import mmap
import os
import re
import shlex
import stat
import sys
from bisect import bisect_left
from contextlib import ExitStack, contextmanager
from importlib import import_module
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
MF = import_module("model_file")

# The element types a transpose copies: the bytes move, they are never read as numbers.
ELEMENT = {"BF16": ("<u2", 2), "F32": ("<u4", 4)}
# The section a tensor lives in when its meta entry does not name one.
DEFAULT_SECTION = "gguf"
# The pack section holding tensor metadata.
META_SECTION = "meta"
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
# Elements in a batch of transpose indices during undo validation.
CHECK_ELEMENTS = 1 << 18
# How many tensor names a refusal lists before it says how many more there are.
NAMES_SHOWN = 20
# Match argparse’s status for an invalid command.
REFUSED = 2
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
    left = memoryview(data)
    while left:
        n = os.write(fd, left)
        if n <= 0:
            raise OSError(errno.EIO, "the write made no progress")
        left = left[n:]


def _header_of(fd: int) -> dict:
    """The pack's header and its section table, read from the file object."""
    return _parse_header(_read_at(fd, 0, MF.HEADER_BYTES))


def _parse_header(head: bytes) -> dict:
    if len(head) != MF.HEADER_BYTES:
        raise ValueError("the pack is shorter than its header")
    magic, version, n, file_bytes, part, extra, _pad, pack_id = MF.HEADER.unpack_from(head, 0)
    if magic != MF.MAGIC:
        raise ValueError("the pack's header is not a .basalt header (it is damaged, or this is not a pack)")
    if version not in (MF.LEGACY_VERSION, MF.VERSION) or n > MF.MAX_SECTIONS or part:
        raise ValueError("unsupported .basalt header")
    sections = {}
    for i in range(n):
        raw_name, off, size, digest, pt, _rest = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
        name = raw_name.rstrip(b"\0").decode()
        if name in sections:
            raise ValueError(f"duplicate section {name!r}")
        sections[name] = {"offset": off, "bytes": size, "sha256": digest, "part": pt}
    return {"header": head, "version": version, "file_bytes": file_bytes, "part": part, "extra": extra,
            "pack_id": pack_id, "sections": sections}


def _check_sections(head: dict, file_bytes: int) -> None:
    end = MF.HEADER_BYTES
    for name, section in sorted(head["sections"].items(), key=lambda item: item[1]["offset"]):
        start = section["offset"]
        if section["part"] or start < end or start + section["bytes"] > file_bytes:
            raise ValueError(f"{name}: its section overlaps or lies outside the pack; {NO_CHANGE}")
        end = start + section["bytes"]


def _meta_of(fd: int, sections: dict) -> tuple[bytes, dict]:
    """The meta section's bytes and what they say."""
    if META_SECTION not in sections:
        raise ValueError("the pack has no meta section")
    raw = _read_at(fd, sections[META_SECTION]["offset"], sections[META_SECTION]["bytes"])
    if len(raw) != sections[META_SECTION]["bytes"]:
        raise ValueError("the pack ends inside its meta section")
    if hashlib.sha256(raw).digest() != sections[META_SECTION]["sha256"]:
        raise ValueError("the pack's meta section does not match its hash; restore or rebuild the pack")
    return raw, json.loads(raw.decode("utf-8"))


def _tensor_table(meta: dict) -> dict:
    tensors = meta.get("tensors") if isinstance(meta, dict) else None
    if not isinstance(tensors, dict):
        raise ValueError(f"the pack needs a tensor table; restore or rebuild it; {NO_CHANGE}")
    for name, entry in tensors.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("section", DEFAULT_SECTION), str):
            raise ValueError(f"{name}: invalid tensor metadata; restore or rebuild the pack; {NO_CHANGE}")
        if "type" in entry and not isinstance(entry["type"], str):
            raise ValueError(f"{name}: invalid tensor type; restore or rebuild the pack; {NO_CHANGE}")
    return tensors


def _picked(meta: dict, pattern: str) -> list[tuple[str, dict]]:
    """(name, entry) of every tensor of the pack whose name matches the pattern, in name order; refuses a tensor
    a transpose cannot copy."""
    try:
        rx = re.compile(pattern)
    except re.error as e:
        raise ValueError(f"{pattern!r} is not a regular expression: {e}") from e
    tensors = _tensor_table(meta)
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
        if not isinstance(shape, list) or len(shape) != 2:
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


def _plan(sections: dict, file_bytes: int, tensors: dict, picked: list[tuple[str, dict]]) -> list[dict]:
    """What the tool does to each picked tensor: the section it lives in, where its bytes are in the pack and how
    many they are. Every range is checked against the section, against the file and against the others."""
    plan = [_plan_one(sections, file_bytes, name, entry) for name, entry in picked]
    _no_overlap(plan, sections, tensors)
    return plan


def _plan_one(sections: dict, file_bytes: int, name: str, entry: dict) -> dict:
    """One picked tensor: the section it lives in, where its bytes are in the pack and how many they are. The range
    is checked against the section and against the pack."""
    section = entry.get("section", DEFAULT_SECTION)
    if section == META_SECTION:
        raise ValueError(f"{name}: tensors cannot overlap the pack's metadata; {NO_CHANGE}")
    if section not in sections:
        raise ValueError(f"{name}: the pack has no section {section!r}; {NO_CHANGE}")
    if "offset" not in entry:
        raise ValueError(f"{name}: the meta has no 'offset'; restore or rebuild the pack; {NO_CHANGE}")
    size = _matrix_bytes(name, entry)
    if type(entry["offset"]) is not int or type(entry.get("bytes", size)) is not int:
        raise ValueError(f"{name}: offset and byte count must be integers; {NO_CHANGE}")
    if entry.get("bytes", size) != size:
        raise ValueError(f"{name}: the meta says {entry['bytes']} bytes, its shape says {size}; {NO_CHANGE}")
    off = sections[section]["offset"] + entry["offset"]
    if off < sections[section]["offset"] or off + size > sections[section]["offset"] + sections[section]["bytes"]:
        raise ValueError(f"{name}: its bytes lie outside the {section} section; {NO_CHANGE}")
    if off + size > file_bytes:
        raise ValueError(f"{name}: its bytes lie outside the pack; {NO_CHANGE}")
    return {"name": name, "section": section, "offset": off, "bytes": size,
            "shape": entry["shape"], "type": entry["type"]}


def _matrix_bytes(name: str, entry: dict) -> int:
    if entry.get("type") not in ELEMENT:
        raise ValueError(f"{name}: cannot infer its byte count from its type; {NO_CHANGE}")
    shape = entry.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError(f"{name}: the meta has no usable 'shape'; restore or rebuild the pack; {NO_CHANGE}")
    if any(type(d) is not int for d in shape):
        raise ValueError(f"{name}: the meta's shape {shape} is not two whole numbers; restore or rebuild the pack; "
                         f"{NO_CHANGE}")
    cols, rows = shape
    if cols <= 0 or rows <= 0:
        raise ValueError(f"{name}: a tensor of shape {shape}; every dimension must be positive; {NO_CHANGE}")
    return cols * rows * ELEMENT[entry["type"]][1]


def _no_overlap(plan: list[dict], sections: dict, tensors: dict) -> None:
    """A write must not touch another tensor, even one outside the selection."""
    ranges = sorted((rec["offset"], rec["offset"] + rec["bytes"], rec["name"]) for rec in plan)
    for (_a_start, a_end, a_name), (b_start, _b_end, b_name) in zip(ranges, ranges[1:]):
        if b_start < a_end:
            raise ValueError(f"{a_name} and {b_name}: the pack's meta gives them the same bytes; {NO_CHANGE}")

    selected = {rec["name"] for rec in plan}
    affected = {rec["section"] for rec in plan}
    starts = [start for start, _, _ in ranges]
    for name, entry in tensors.items():
        section = entry.get("section", DEFAULT_SECTION)
        if name in selected or section not in affected:
            continue
        offset = entry.get("offset")
        size = entry["bytes"] if "bytes" in entry else _matrix_bytes(name, entry)
        if type(offset) is not int or type(size) is not int or size <= 0:
            raise ValueError(f"{name}: cannot verify the tensor range in {section}; {NO_CHANGE}")
        start = sections[section]["offset"] + offset
        # Disjoint selected ranges have increasing ends. Check the last possible intersection.
        i = bisect_left(starts, start + size) - 1
        if i >= 0 and ranges[i][1] > start:
            raise ValueError(f"{ranges[i][2]} and {name}: the pack's meta gives them the same bytes; {NO_CHANGE}")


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


@contextmanager
def _new_backup(path: str):
    """Reserve a private backup directory and pin it and its parent for the operation."""
    parent, name = os.path.split(path.rstrip(os.sep))
    parent = parent or os.curdir
    os.makedirs(parent, exist_ok=True)
    parent_fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        except FileExistsError as e:
            raise ValueError(f"{path}: the backup path exists; use a new one; {NO_CHANGE}") from e
        dirfd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            if os.fstat(dirfd).st_uid != os.geteuid():
                raise ValueError(f"{path}: the backup directory changed while being opened; {NO_CHANGE}")
            _sync(parent_fd)
            yield dirfd
        finally:
            os.close(dirfd)
    finally:
        os.close(parent_fd)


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
            _write_at(out, size - left, b)
            left -= len(b)
        _sync(out)
    finally:
        os.close(out)


def _backup_name(name: str) -> str:
    """The name of a file of the backup: a plain name, so it cannot reach outside the backup."""
    if not name or os.sep in name or name in (".", ".."):
        raise ValueError(f"{name}: not the name of a file in the backup")
    return name


@contextmanager
def _backup_file(dirfd: int, name: str):
    """Open a private regular file without following links or blocking on a pipe."""
    fd = os.open(_backup_name(name), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dirfd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
            raise ValueError(f"{name}: expected a regular file owned only by this backup; {NO_CHANGE}")
        yield fd
    finally:
        os.close(fd)


def _read_backup_file(dirfd: int, name: str, size: int | None = None) -> bytes:
    """Read a structural backup file through the backup directory."""
    with _backup_file(dirfd, name) as fd:
        actual = os.fstat(fd).st_size
        if size is not None and actual != size:
            raise ValueError(f"{name}: the backup file has the wrong size; {NO_CHANGE}")
        return _read_at(fd, 0, actual)


def _manifest_bytes(manifest: dict) -> bytes:
    return json.dumps(manifest, indent=1).encode("utf-8")


def _write_manifest(dirfd: int, manifest: dict) -> None:
    """The manifest, written last: a backup without one is not a backup."""
    _write_backup_file(dirfd, MANIFEST_NAME, _manifest_bytes(manifest))


def _read_manifest(dirfd: int) -> dict:
    """The backup's manifest: a directory without one is not a backup."""
    try:
        raw = _read_backup_file(dirfd, MANIFEST_NAME)
    except FileNotFoundError as e:
        raise ValueError(f"not a backup directory (no {MANIFEST_NAME})") from e
    manifest = json.loads(raw.decode("utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"the backup manifest must be a JSON object; {NO_CHANGE}")
    if manifest.get("version") != MANIFEST_VERSION:
        raise ValueError(f"manifest version {manifest.get('version')}; this tool reads version {MANIFEST_VERSION}")
    return manifest


@contextmanager
def _verify_backup(dirfd: int, manifest: dict):
    """Pin every verified tensor until the last possible restore, including immediate rollback."""
    with ExitStack() as stack:
        files = {}
        for rec in manifest["tensors"]:
            src = stack.enter_context(_backup_file(dirfd, rec["file"]))
            if os.fstat(src).st_size != rec["bytes"]:
                raise ValueError(f"{rec['name']}: the backup does not hold the bytes its manifest records")
            digest = hashlib.sha256()
            for data in _file_chunks(src, 0, rec["bytes"]):
                digest.update(data)
            if digest.hexdigest() != rec["sha256"]:
                raise ValueError(f"{rec['name']}: the backup does not hold the bytes its manifest records")
            files[rec["file"]] = src
        yield files


def _saved_bytes(dirfd: int, name: str, size: int, digest: str) -> bytes:
    raw = _read_backup_file(dirfd, name, size)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{name}: the backup does not hold what its manifest records")
    return raw


def _transpose_view(raw, rec: dict) -> np.ndarray:
    """Interpret the stored orientation and expose its transpose without copying the tensor."""
    dtype = ELEMENT[rec["type"]][0]
    cols, rows = rec["shape"]
    return np.frombuffer(raw, dtype=dtype).reshape(cols, rows).T


def _transposed(raw: bytes, rec: dict) -> bytes:
    return _transpose_view(raw, rec).tobytes()


def _file_chunks(fd: int, start: int, end: int):
    while start < end:
        size = min(CHUNK, end - start)
        data = _read_at(fd, start, size)
        if len(data) != size:
            raise ValueError("the pack ends inside a section")
        yield data
        start += size


def _digest_after(fd: int, section: dict, recs: list[dict]) -> bytes:
    """The SHA-256 of a section's bytes after the patch: the section's bytes with the picked tensors replaced by
    their transposes, read in chunks."""
    original = hashlib.sha256()
    transposed = hashlib.sha256()
    pos = section["offset"]
    end = pos + section["bytes"]
    for rec in sorted(recs, key=lambda r: r["offset"]):
        for data in _file_chunks(fd, pos, rec["offset"]):
            original.update(data)
            transposed.update(data)
        raw = _read_at(fd, rec["offset"], rec["bytes"])
        original.update(raw)
        transposed.update(_transposed(raw, rec))
        pos = rec["offset"] + rec["bytes"]
    for data in _file_chunks(fd, pos, end):
        original.update(data)
        transposed.update(data)
    if original.digest() != section["sha256"]:
        raise ValueError(f"{recs[0]['section']}: the section does not match its digest; {NO_CHANGE}")
    return transposed.digest()


def _planned_header(fd: int, head: dict, plan: list[dict]) -> bytes:
    """The header the pack will have after the patch: the changed sections' digests computed from the bytes the
    patch will write, so the backup can name the pack's state after the patch."""
    by_section = {}
    for rec in plan:
        by_section.setdefault(rec["section"], []).append(rec)
    digests = {}
    for name, section in head["sections"].items():
        if name in by_section:
            digests[name] = _digest_after(fd, section, by_section[name])
        elif _section_digest(fd, section) != section["sha256"]:
            raise ValueError(f"{name}: the section does not match its digest; {NO_CHANGE}")
    return _header_with_digests(head, digests)


def _section_digest(fd: int, section: dict) -> bytes:
    digest = hashlib.sha256()
    start = section["offset"]
    for data in _file_chunks(fd, start, start + section["bytes"]):
        digest.update(data)
    return digest.digest()


def _header_with_digests(head: dict, digests: dict) -> bytes:
    table = [(name, section["part"], section["offset"], section["bytes"], digests.get(name, section["sha256"]))
             for name, section in head["sections"].items()]
    pack_id = head["pack_id"]
    if any(pack_id):
        pack_id = MF.pack_id_of(table)
    return MF.build_header(head["part"], head["extra"], pack_id, head["file_bytes"], table, version=head["version"])


def _restore_tensor(fd: int, files: dict, rec: dict) -> None:
    """Copy from the same open file that passed verification."""
    offset = rec["offset"]
    for data in _file_chunks(files[rec["file"]], 0, rec["bytes"]):
        _write_at(fd, offset, data)
        offset += len(data)


def _validate_records(manifest: dict, head: dict, meta: dict) -> None:
    """Every record of the manifest against the backup's own meta: the ranges must lie inside the pack and not
    overlap, and the names, the shapes, the types and the offsets must agree."""
    _check_ranges(manifest)
    _check_against_meta(manifest, head, meta)
    _no_overlap(manifest["tensors"], head["sections"], meta["tensors"])


def _check_record_types(rec: object) -> None:
    """One manifest record: the integers, the dimensions and the strings it must carry."""
    if not isinstance(rec, dict) or any(type(rec.get(k)) is not int for k in ("offset", "bytes")):
        raise ValueError(f"the backup needs integer tensor offsets and byte counts; {NO_CHANGE}")
    if not isinstance(rec.get("shape"), list) or any(type(d) is not int for d in rec["shape"]):
        raise ValueError(f"the backup needs integer tensor dimensions; {NO_CHANGE}")
    if any(not isinstance(rec.get(k), str) for k in ("name", "file")):
        raise ValueError(f"the backup needs a tensor name and filename as strings; {NO_CHANGE}")


def _check_ranges(manifest: dict) -> None:
    """Every range of the manifest: inside the pack, and no two of them overlapping."""
    records = manifest["tensors"]
    if not isinstance(records, list) or not records:
        raise ValueError(f"the backup needs a nonempty tensor list; {NO_CHANGE}")
    ranges = []
    for rec in records:
        _check_record_types(rec)
        name = rec["name"]
        if rec["bytes"] <= 0 or rec["offset"] < MF.HEADER_BYTES or rec["offset"] + rec["bytes"] > manifest["pack_bytes"]:
            raise ValueError(f"{name}: the backup's range lies outside the pack")
        ranges.append((rec["offset"], rec["offset"] + rec["bytes"], name))
    ranges.sort()
    for (_a_start, a_end, a_name), (b_start, _b_end, b_name) in zip(ranges, ranges[1:]):
        if b_start < a_end:
            raise ValueError(f"{a_name} and {b_name}: the backup's ranges overlap")


def _check_against_meta(manifest: dict, head: dict, meta: dict) -> None:
    tensors = _tensor_table(meta)
    fields = ("name", "section", "offset", "bytes", "shape", "type")
    for i, rec in enumerate(manifest["tensors"]):
        name = rec["name"]
        entry = tensors.get(name)
        if entry is None:
            raise ValueError(f"{name}: the backup's meta does not hold this tensor")
        expected = _plan_one(head["sections"], head["file_bytes"], name, entry)
        if any(expected[key] != rec[key] for key in fields):
            raise ValueError(f"{name}: the backup's meta disagrees with its manifest")
        if _backup_name(rec["file"]) != TENSOR_FILE % i:
            raise ValueError(f"{name}: unexpected tensor filename in the backup")


def write_at(fd: int, off: int, data: bytes) -> None:
    """The data at off of the pack: the one place the tool writes into the pack."""
    _write_at(fd, off, data)


def _say(lines: list[str], result: str = "patched") -> None:
    """The outcome on stdout; when the output fails (a closed pipe), on stderr instead: the pack is already patched,
    so the run still succeeded."""
    try:
        for line in lines:
            print(line)
        sys.stdout.flush()
    except (OSError, ValueError) as e:
        # A failed buffered flush would otherwise be retried at interpreter shutdown (exit status 120).
        if isinstance(e, BrokenPipeError) and sys.stdout is sys.__stdout__:
            with open(os.devnull, "wb") as sink:
                os.dup2(sink.fileno(), sys.stdout.fileno())
        for line in lines:
            print(f"transpose_tensors: {line}", file=sys.stderr)
        print(f"transpose_tensors: the output failed ({e}); the pack was {result} anyway", file=sys.stderr)


def transpose(path: str, pattern: str, backup: str | None, dry_run: bool = False) -> list[str]:
    """Transposes the picked tensors of the pack at path in place, with the backup in the directory backup; returns
    the names of the tensors it transposed. A dry run changes nothing."""
    if not dry_run and not backup:
        raise ValueError(NO_BACKUP)
    fd = os.open(path, os.O_RDONLY if dry_run else os.O_RDWR)
    try:
        _lock(fd)
        head = _header_of(fd)
        if head["extra"]:
            raise ValueError("a pack of parts is not read by this tool; join it first (tools/resplit.py); "
                             f"{NO_CHANGE}")
        if head["file_bytes"] != os.fstat(fd).st_size:
            raise ValueError(f"the file's size differs from its header; {NO_CHANGE}")
        _check_sections(head, head["file_bytes"])
        meta_raw, meta = _meta_of(fd, head["sections"])
        picked = _picked(meta, pattern)
        plan = _plan(head["sections"], head["file_bytes"], meta["tensors"], picked)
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
        with _new_backup(backup) as dirfd, ExitStack() as stack:
            manifest, files = _write_backup(fd, dirfd, backup, head, meta_raw, plan, after, stack)
            _patch(fd, files, backup, plan, head, after)
    finally:
        os.close(fd)
    _outcome(path, backup, plan, manifest)
    return [rec["name"] for rec in plan]


def _write_backup(fd: int, dirfd: int, backup: str, head: dict, meta_raw: bytes, plan: list[dict],
                  after: bytes, stack: ExitStack) -> tuple[dict, dict]:
    """The backup directory: the header, the meta, every picked tensor's bytes and the manifest that names them.
    It is read back before the caller writes the pack."""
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
        if _read_backup_file(dirfd, MANIFEST_NAME) != _manifest_bytes(manifest):
            raise ValueError("the saved backup manifest differs from the write plan")
        _saved_bytes(dirfd, HEADER_NAME, MF.HEADER_BYTES, manifest["header_sha256"])
        _saved_bytes(dirfd, META_NAME, len(meta_raw), manifest["meta_sha256"])
        files = stack.enter_context(_verify_backup(dirfd, manifest))
        _sync(dirfd)
    except (OSError, ValueError) as e:
        raise ValueError(f"{e}; the pack was not changed, but the backup in {backup} is partial: remove it, or "
                         f"choose another path, before trying again") from e
    print(f"backup in {backup}: the header, the meta and {_count(len(plan), 'tensor')}", flush=True)
    return manifest, files


def _outcome(path: str, backup: str, plan: list[dict], manifest: dict) -> None:
    """What the run did, and what to do about the warm copy of the old bytes (only when the pack's identity moved)."""
    lines = [f"{_count(len(plan), 'tensor')} transposed"]
    if manifest["header_sha256"] != manifest["header_after_sha256"]:
        lines.append("the engine refuses a stale warm copy and logs its path: remove that copy")
        lines.append("(this build has no command that writes one; the engine runs without a warm tier until it does)")
    cwd = os.getcwd()
    args = ["python3", TOOL, os.path.join(cwd, path), "--undo", os.path.join(cwd, backup)]
    lines.append(f"to undo: {shlex.join(args)}")
    _say(lines)


def _patch(fd: int, files: dict, backup: str, plan: list[dict], head: dict, after: bytes) -> None:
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
            _restore(fd, files, written, head)
        except (OSError, ValueError) as restore_error:
            e.add_note(f"the pack was NOT restored from {backup}: {restore_error}; restore it from that backup "
                       f"before using it")
        else:
            e.add_note(f"the pack was restored from {backup}; it is byte for byte what it was")
        raise


def _restore(fd: int, files: dict, written: list[dict], head: dict) -> None:
    """Put back the tensors the patch reached and the original header."""
    for rec in written:
        _restore_tensor(fd, files, rec)
    _sync(fd)
    _write_at(fd, 0, head["header"])
    _sync(fd)


def undo(path: str, backup: str) -> None:
    """Restores the pack at path from a backup directory: every picked tensor's bytes, the meta and the header, so
    the pack is byte for byte what it was. A pack this backup did not make is refused."""
    fd = os.open(path, os.O_RDWR)
    try:
        _lock(fd)
        dirfd = _open_backup_dir(backup)
        try:
            manifest = _read_manifest(dirfd)
            head = _parse_header(_saved_bytes(dirfd, HEADER_NAME, MF.HEADER_BYTES, manifest["header_sha256"]))
            meta_section = _validate_backup_layout(fd, manifest, head)
            meta_raw = _saved_bytes(dirfd, META_NAME, meta_section["bytes"], manifest["meta_sha256"])
            if hashlib.sha256(meta_raw).digest() != meta_section["sha256"]:
                raise ValueError(f"the backup's meta does not match its saved header; {NO_CHANGE}")
            _validate_records(manifest, head, json.loads(meta_raw))
            with _verify_backup(dirfd, manifest) as files:
                _restore_pack(fd, files, manifest, head, meta_raw)
        finally:
            os.close(dirfd)
    finally:
        os.close(fd)


def _open_backup_dir(path: str) -> int:
    """The backup directory, opened for reading: a path that is not one is refused."""
    if not os.path.isdir(path):
        raise ValueError(f"{path}: does not exist or is not a directory; use the DIR you gave --backup")
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _validate_backup_layout(fd: int, manifest: dict, head: dict) -> dict:
    size = os.fstat(fd).st_size
    if any(type(manifest.get(k)) is not int for k in ("pack_bytes", "header_bytes", "meta_bytes")):
        raise ValueError(f"the backup needs integer file sizes; {NO_CHANGE}")
    if head["extra"] or head["file_bytes"] != manifest["pack_bytes"] or size != head["file_bytes"]:
        raise ValueError(f"this backup does not belong to this pack: different file size or layout; {NO_CHANGE}")
    _check_sections(head, size)
    sections = head["sections"]
    if META_SECTION not in sections:
        raise ValueError(f"the backup's saved header has no meta section; {NO_CHANGE}")
    if manifest["header_bytes"] != MF.HEADER_BYTES or manifest["meta_bytes"] != sections[META_SECTION]["bytes"]:
        raise ValueError(f"the backup sizes disagree with the saved header; {NO_CHANGE}")
    layout = manifest["sections"]
    if not isinstance(layout, dict) or any(not isinstance(pair, list) or any(type(n) is not int for n in pair)
                                           for pair in layout.values()):
        raise ValueError(f"the backup needs integer section ranges; {NO_CHANGE}")
    if layout != {name: [s["offset"], s["bytes"]] for name, s in sections.items()}:
        raise ValueError(f"the backup's section ranges disagree with its saved header; {NO_CHANGE}")
    return sections[META_SECTION]


def _changed_pack() -> ValueError:
    return ValueError("this pack was changed after the transpose; this backup cannot overwrite those changes: "
                      f"keep this pack and restore a clean copy from the source before using it; {NO_CHANGE}")


def _checked_tensor(fd: int, files: dict, rec: dict, original_hash, transposed_hash) -> bool:
    """Validate partial writes byte by byte while computing both complete tensor digests."""
    with mmap.mmap(files[rec["file"]], rec["bytes"], access=mmap.ACCESS_READ) as mapped:
        return _check_tensor_chunks(fd, mapped, rec, original_hash, transposed_hash)


def _check_tensor_chunks(fd: int, mapped: mmap.mmap, rec: dict, original_hash, transposed_hash) -> bool:
    width = ELEMENT[rec["type"]][1]
    view = _transpose_view(mapped, rec)
    intact = True
    try:
        for start in range(0, view.size, CHECK_ELEMENTS):
            stop = min(start + CHECK_ELEMENTS, view.size)
            transposed = view.flat[start:stop].tobytes()
            source = mapped[start * width:stop * width]
            current = _read_at(fd, rec["offset"] + start * width, len(source))
            if current != source:
                intact = False
                if current != transposed and not _mix_of(current, source, transposed):
                    raise _changed_pack()
            original_hash.update(source)
            transposed_hash.update(transposed)
    finally:
        del view
    return intact


def _mix_of(current: bytes, before: bytes, after: bytes) -> bool:
    if len(current) != len(before):
        return False
    raw, old, new = (np.frombuffer(data, dtype=np.uint8) for data in (current, before, after))
    return bool(np.all((raw == old) | (raw == new)))


def _checked_section(fd: int, files: dict, section: dict, records: list[dict]) -> tuple[bytes, bool]:
    """Verify one affected section and hash the bytes the transpose would write."""
    original = hashlib.sha256()
    transposed = hashlib.sha256()
    pos = section["offset"]
    intact = True
    for rec in sorted(records, key=lambda rec: rec["offset"]):
        for data in _file_chunks(fd, pos, rec["offset"]):
            original.update(data)
            transposed.update(data)
        intact &= _checked_tensor(fd, files, rec, original, transposed)
        pos = rec["offset"] + rec["bytes"]
    for data in _file_chunks(fd, pos, section["offset"] + section["bytes"]):
        original.update(data)
        transposed.update(data)
    if original.digest() != section["sha256"]:
        raise _changed_pack()
    return transposed.digest(), intact


def _check_pack_sections(fd: int, files: dict, head: dict, records: list[dict]) -> tuple[bytes, bool]:
    """Reconstruct both states from the verified backup and the unchanged sections and tensor gaps."""
    digests = {}
    intact = True
    by_section = {}
    for rec in records:
        by_section.setdefault(rec["section"], []).append(rec)
    for name, section in head["sections"].items():
        if name in by_section:
            digests[name], section_intact = _checked_section(fd, files, section, by_section[name])
            intact &= section_intact
        elif _section_digest(fd, section) != section["sha256"]:
            raise _changed_pack()
    return _header_with_digests(head, digests), intact


def _restore_pack(fd: int, files: dict, manifest: dict, head: dict, meta_raw: bytes) -> None:
    before = head["header"]
    current = _read_at(fd, 0, MF.HEADER_BYTES)
    after, intact = _check_pack_sections(fd, files, head, manifest["tensors"])
    if hashlib.sha256(after).hexdigest() != manifest["header_after_sha256"]:
        raise ValueError(f"the backup's transposed header disagrees with its manifest; {NO_CHANGE}")
    if current not in (before, after) and not _mix_of(current, before, after):
        raise ValueError(f"this backup does not belong to this pack: different header; {NO_CHANGE}")
    if current == before and intact:
        print("this pack was not transposed by this backup; there is nothing to undo", flush=True)
        return
    print(f"restoring {_count(len(manifest['tensors']), 'tensor')} from the backup", flush=True)
    for rec in manifest["tensors"]:
        _restore_tensor(fd, files, rec)
    _write_at(fd, head["sections"][META_SECTION]["offset"], meta_raw)
    _sync(fd)
    _write_at(fd, 0, before)
    _sync(fd)
    _say([f"restored {_count(len(manifest['tensors']), 'tensor')}, the meta and the header from the backup"],
         result="restored")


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
        return REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(main())
