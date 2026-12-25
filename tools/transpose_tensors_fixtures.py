"""The fixtures the transpose_tensors tests share: a small pack with a few tensors, the bytes of those tensors, and
the pack's source identity the way the engine computes it.

    python3 -m unittest tools.test_transpose_tensors"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MF = import_module("model_file")

# All bits set in a single fixture byte.
BYTE_MASK = np.iinfo(np.uint8).max
DTYPE = {"BF16": "<u2", "F32": "<u4"}
# The tensors of the test pack: name -> (type, [columns, rows], seed). The bytes of each are stored in the
# orientation opposite to the shape the pack declares: columns rows of rows elements.
TENSORS = {
    "blk.0.ffn_up_shexp.weight": ("BF16", [3, 5], 1),
    "blk.1.ffn_up_shexp.weight": ("BF16", [2, 4], 2),
    "blk.0.ffn_gate_inp.weight": ("BF16", [5, 7], 3),
    "output.weight": ("F32", [4, 6], 4),
}
UPCALL = r".*ffn_up_shexp.*"
META_NAME = "meta"
# The room the meta section leaves for a test that rewrites it: the JSON may grow by this many bytes.
META_PADDING = 64


def elements(shape) -> int:
    """How many elements a tensor of this shape holds."""
    n = 1
    for d in shape:
        n *= d
    return n


def raw_bytes(tname: str, n: int, seed: int) -> bytes:
    """The bytes of a tensor: distinct per seed, so a byte order that is wrong shows."""
    if tname not in DTYPE:
        return bytes((seed + i) & BYTE_MASK for i in range(n))
    base = (seed * 1013 + np.arange(n) * 7) % (np.iinfo(DTYPE[tname]).max + 1)
    return base.astype(DTYPE[tname]).tobytes()


def stored_bytes(name: str, tensors=None) -> bytes:
    """The bytes the pack holds for a tensor before any transpose."""
    tname, shape, seed = (tensors or TENSORS)[name]
    return raw_bytes(tname, elements(shape), seed)


def transposed_bytes(name: str, tensors=None) -> bytes:
    """The bytes the tool must write: the stored bytes read as (columns, rows), written as their transpose."""
    tname, shape, _seed = (tensors or TENSORS)[name]
    cols, rows = shape
    a = np.frombuffer(stored_bytes(name, tensors), dtype=DTYPE[tname]).reshape(cols, rows)
    return np.ascontiguousarray(a.T).tobytes()


def transposed_by_hand(name: str, tensors=None) -> bytes:
    """The bytes the tool must write, worked out with index arithmetic and no NumPy: the element at (row, column) of
    the new tensor is the element at (column, row) of the stored one."""
    tname, shape, _seed = (tensors or TENSORS)[name]
    cols, rows = shape
    values = np.frombuffer(stored_bytes(name, tensors), dtype=DTYPE[tname])
    out = []
    for row in range(rows):
        for col in range(cols):
            out.append(values[col * rows + row])
    return np.array(out, dtype=DTYPE[tname]).tobytes()


def build_pack(path: Path, tensors=None, extra=(("tokenizer/vocab.json", b'{"a": 0}'),), sections=None,
               meta_first: bool = False, meta_padding: int = 0) -> Path:
    """A pack whose gguf section holds the tensors' bytes and whose meta names them. A tensor in `sections` lives in
    that section instead, and its meta entry names the section. `meta_first` writes the meta before the other
    sections, so a pack can be cut short inside the gguf section and still have a readable meta."""
    tensors = TENSORS if tensors is None else tensors
    sections = sections or {}
    bodies: dict[str, bytearray] = {}
    entries = {}
    for name in sorted(tensors):
        tname, shape, seed = tensors[name]
        section = sections.get(name, "gguf")
        body = bodies.setdefault(section, bytearray())
        off = len(body)
        off += (-off) % MF.TENSOR_ALIGN
        body += b"\0" * (off - len(body))
        raw = raw_bytes(tname, elements(shape), seed)
        body += raw
        entries[name] = {"type": tname, "shape": list(shape), "bytes": len(raw), "offset": off}
        if section != "gguf":
            entries[name]["section"] = section
    meta = {"format": "basalt", "version": 3, "name": "Tiny", "tensors": entries}
    raw_meta = json.dumps(meta, separators=(",", ":")).encode() + b" " * meta_padding
    w = MF.ModelWriter(str(path))
    if meta_first:
        w.add_bytes(META_NAME, raw_meta)
    for section in sorted(bodies):
        w.add_bytes(section, bytes(bodies[section]))
    for name, data in extra:
        w.add_bytes(name, data)
    if not meta_first:
        w.add_bytes(META_NAME, raw_meta)
    w.close()
    return path


def pack_identity(m: MF.ModelFile, block_bytes: int = 0, warm_format: str = "") -> bytes:
    """The source-pack identity the engine computes (src/moe/pack_identity.hpp): the SHA-256 over the section names
    and digests, the pack's size and the warm format's name. A warm copy records it and is refused when it is not
    the pack's (src/models/ergo/warm_pack.cpp)."""
    h = hashlib.sha256()
    h.update(b"basalt-pack-identity v1\n")
    for name in sorted(m.sections):
        raw = name.encode()
        h.update(struct.pack("<I", len(raw)))
        h.update(raw)
        h.update(m.sections[name][2])
    h.update(struct.pack("<Q", m.total_bytes))
    h.update(struct.pack("<Q", block_bytes))
    h.update(struct.pack("<I", len(warm_format.encode())))
    h.update(warm_format.encode())
    return h.digest()


def set_file_bytes(pack: Path, size: int) -> None:
    """The header with the pack's size changed: a pack whose table says more than the file holds."""
    with open(pack, "r+b") as f:
        head = f.read(MF.HEADER_BYTES)
        magic, version, n, _file_bytes, part, extra, pad, pack_id = MF.HEADER.unpack_from(head, 0)
        f.seek(0)
        f.write(MF.HEADER.pack(magic, version, n, size, part, extra, pad, pack_id) + head[MF.HEADER.size:])


def rewrite_digests(pack: Path, names=()) -> None:
    """The header with the digests of the named sections read from the file again (every section when none is
    named): a test that rewrites a section's bytes needs the pack to stay valid."""
    with open(pack, "r+b") as f:
        head = f.read(MF.HEADER_BYTES)
        _magic, version, n, file_bytes, part, extra, _pad, pack_id = MF.HEADER.unpack_from(head, 0)
        table = []
        for i in range(n):
            raw_name, off, size, digest, pt, _rest = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
            name = raw_name.rstrip(b"\0").decode()
            if not names or name in names:
                h = hashlib.sha256()
                f.seek(off)
                left = size
                while left:
                    b = f.read(min(MF.COPY_CHUNK, left))
                    h.update(b)
                    left -= len(b)
                digest = h.digest()
            table.append((name, pt, off, size, digest))
        f.seek(0)
        f.write(MF.build_header(part, extra, pack_id, file_bytes, table, version=version))


def rewrite_meta(pack: Path, meta: dict) -> None:
    offset, size = MF.ModelFile(str(pack)).section(META_NAME)
    raw = json.dumps(meta, separators=(",", ":")).encode()
    if len(raw) > size:
        raise ValueError("new metadata exceeds the fixture's meta section")
    with open(pack, "r+b") as f:
        f.seek(offset)
        f.write(raw.ljust(size, b" "))
    rewrite_meta_digest(pack)


def rewrite_meta_digest(pack: Path) -> None:
    """The header with the meta section's digest read from the file again: a test that rewrites the meta's bytes
    needs the pack to stay valid."""
    rewrite_digests(pack, {META_NAME})


def make_symmetric(pack: Path, name: str) -> None:
    """The pack's tensor made its own transpose: the bytes of a symmetric matrix, and the pack's digests fixed."""
    m = MF.ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    entry = meta["tensors"][name]
    cols, rows = entry["shape"]
    raw = m.read(entry.get("section", "gguf"))[entry["offset"]:entry["offset"] + entry["bytes"]]
    a = np.frombuffer(raw, dtype="<u2").reshape(cols, rows)
    sym = ((a.astype(np.uint32) + a.T.astype(np.uint32)) % (np.iinfo(np.uint16).max + 1)).astype("<u2").tobytes()
    with open(pack, "r+b") as f:
        f.seek(m.section(entry.get("section", "gguf"))[0] + entry["offset"])
        f.write(sym)
    rewrite_digests(pack, {entry.get("section", "gguf")})
