"""Tests for tools/transpose_tensors.py: the in-place transpose of a pack's named 2-D tensors.

    python3 -m unittest tools.test_transpose_tensors

Every test builds a small pack of its own (a gguf section with a few tensors, a meta section naming them and one
more section), so a test sees which bytes change, which digests change and what an undo restores.

The contract, as the tool's docstring states it: a pack declares a tensor's shape as [columns, rows] (the GGUF
shape: the loader reads the bytes as rows of columns elements), and the bytes of a tensor in the wrong
orientation are stored the other way round, as columns rows of rows elements. The tool writes them in the declared
orientation and leaves the shape alone, so the loader reads the matrix the bytes held, transposed.
"""
import contextlib
import hashlib
import io
import json
import os
import shlex
import struct
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path

import numpy as np

# The pack format's reader and writer and the tool under test, from this directory (tools/).
sys.path.insert(0, str(Path(__file__).resolve().parent))
MF = import_module("model_file")
T = import_module("transpose_tensors")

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


def elements(shape) -> int:
    """How many elements a tensor of this shape holds."""
    n = 1
    for d in shape:
        n *= d
    return n


def raw_bytes(tname: str, n: int, seed: int) -> bytes:
    """The bytes of a tensor: distinct per seed, so a byte order that is wrong shows."""
    if tname not in DTYPE:
        return bytes((seed + i) & 0xFF for i in range(n))
    base = (seed * 1013 + np.arange(n) * 7) % (1 << (8 * np.dtype(DTYPE[tname]).itemsize))
    return base.astype(DTYPE[tname]).tobytes()


def stored_bytes(name: str) -> bytes:
    """The bytes the pack holds for a tensor of TENSORS, before any transpose."""
    tname, shape, seed = TENSORS[name]
    return raw_bytes(tname, elements(shape), seed)


def transposed_bytes(name: str) -> bytes:
    """The bytes the tool must write: the stored bytes read as (columns, rows), written as their transpose."""
    tname, shape, _seed = TENSORS[name]
    cols, rows = shape
    a = np.frombuffer(stored_bytes(name), dtype=DTYPE[tname]).reshape(cols, rows)
    return np.ascontiguousarray(a.T).tobytes()


def build_pack(path: Path, tensors=None, extra=(("tokenizer/vocab.json", b'{"a": 0}'),), sections=None,
               meta_first: bool = False) -> Path:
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
    raw_meta = json.dumps(meta, separators=(",", ":")).encode()
    w = MF.ModelWriter(str(path))
    if meta_first:
        w.add_bytes("meta", raw_meta)
    for section in sorted(bodies):
        w.add_bytes(section, bytes(bodies[section]))
    for name, data in extra:
        w.add_bytes(name, data)
    if not meta_first:
        w.add_bytes("meta", raw_meta)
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


def _rewrite_meta_digest(pack: Path) -> None:
    """The pack's header with the meta section's digest read from the file again: a test that rewrites the meta's
    bytes needs the pack to stay valid."""
    with open(pack, "r+b") as f:
        head = f.read(MF.HEADER_BYTES)
        _magic, version, n, file_bytes, part, extra, _pad, pack_id = MF.HEADER.unpack_from(head, 0)
        table = []
        for i in range(n):
            raw_name, off, size, digest, pt, _rest = MF.ENTRY.unpack_from(head, MF.HEADER.size + i * MF.ENTRY.size)
            name = raw_name.rstrip(b"\0").decode()
            if name == "meta":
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


def _set_file_bytes(pack: Path, size: int) -> None:
    """The header with the pack's size changed: a pack whose table says more than the file holds."""
    with open(pack, "r+b") as f:
        head = f.read(MF.HEADER_BYTES)
        magic, version, n, _file_bytes, part, extra, pad, pack_id = MF.HEADER.unpack_from(head, 0)
        f.seek(0)
        f.write(MF.HEADER.pack(magic, version, n, size, part, extra, pad, pack_id) + head[MF.HEADER.size:])


class Transpose(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.pack = build_pack(self.t / "tiny.basalt")
        self.before = self.pack.read_bytes()
        self.meta_before = MF.ModelFile(str(self.pack)).read("meta")

    def tearDown(self):
        self.tmp.cleanup()

    def tensor_bytes(self, name: str) -> bytes:
        """The bytes the pack holds for a tensor now."""
        m = MF.ModelFile(str(self.pack))
        e = json.loads(m.read("meta"))["tensors"][name]
        raw = m.read(e.get("section", "gguf"))
        return raw[e["offset"]:e["offset"] + e["bytes"]]

    def test_transposes_one_tensor(self):
        picked = T.transpose(str(self.pack), r"blk\.0\.ffn_up_shexp\.weight", str(self.t / "backup"))
        self.assertEqual(picked, ["blk.0.ffn_up_shexp.weight"])
        self.assertEqual(self.tensor_bytes("blk.0.ffn_up_shexp.weight"),
                         transposed_bytes("blk.0.ffn_up_shexp.weight"))
        for other in ("blk.1.ffn_up_shexp.weight", "blk.0.ffn_gate_inp.weight", "output.weight"):
            self.assertEqual(self.tensor_bytes(other), stored_bytes(other), other)

    def test_transposes_several_tensors(self):
        picked = T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        self.assertEqual(picked, ["blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"])
        for name in picked:
            self.assertEqual(self.tensor_bytes(name), transposed_bytes(name), name)
        for other in ("blk.0.ffn_gate_inp.weight", "output.weight"):
            self.assertEqual(self.tensor_bytes(other), stored_bytes(other), other)

    def test_the_shape_of_a_transposed_tensor_does_not_change(self):
        before = json.loads(self.meta_before)["tensors"]
        T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        after = json.loads(MF.ModelFile(str(self.pack)).read("meta"))["tensors"]
        for name in ("blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"):
            self.assertEqual(after[name]["shape"], before[name]["shape"], name)
            self.assertEqual(after[name]["offset"], before[name]["offset"], name)
            self.assertEqual(after[name]["bytes"], before[name]["bytes"], name)

    def test_dry_run_changes_nothing(self):
        backup = self.t / "backup"
        picked = T.transpose(str(self.pack), UPCALL, str(backup), dry_run=True)
        self.assertEqual(picked, ["blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"])
        self.assertEqual(self.pack.read_bytes(), self.before)
        self.assertFalse(backup.exists())

    def test_the_backup_holds_what_the_undo_needs(self):
        backup = self.t / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertEqual(sorted(p.name for p in backup.iterdir()),
                         ["blk.0.ffn_up_shexp.weight.bin", "blk.1.ffn_up_shexp.weight.bin",
                          "header.bin", "manifest.json", "meta.bin"])
        manifest = json.loads((backup / "manifest.json").read_text())
        self.assertEqual([r["name"] for r in manifest["tensors"]],
                         ["blk.0.ffn_up_shexp.weight", "blk.1.ffn_up_shexp.weight"])
        for r in manifest["tensors"]:
            self.assertEqual((backup / r["file"]).read_bytes(), stored_bytes(r["name"]), r["name"])
            self.assertEqual(r["sha256"], hashlib.sha256(stored_bytes(r["name"])).hexdigest(), r["name"])
        self.assertEqual((backup / "header.bin").read_bytes(), self.before[:MF.HEADER_BYTES])
        self.assertEqual((backup / "meta.bin").read_bytes(), self.meta_before)

    def test_undo_restores_every_byte(self):
        backup = self.t / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertNotEqual(self.pack.read_bytes(), self.before)
        T.undo(str(self.pack), str(backup))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_digests_are_rewritten(self):
        before = MF.ModelFile(str(self.pack))
        digests = {n: before.sections[n][2] for n in before.names()}
        T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        after = MF.ModelFile(str(self.pack))
        self.assertNotEqual(after.sections["gguf"][2], digests["gguf"])
        for name in ("meta", "tokenizer/vocab.json"):
            self.assertEqual(after.sections[name][2], digests[name], name)
        for name in after.names():
            self.assertTrue(after.verify(name), name)

    def test_the_source_identity_moves_and_a_stale_warm_copy_is_refused(self):
        before = pack_identity(MF.ModelFile(str(self.pack)))
        T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        after = pack_identity(MF.ModelFile(str(self.pack)))
        stale = before.hex()                       # what a warm copy of the old bytes records
        self.assertNotEqual(stale, after.hex())    # so the engine refuses that copy
        T.undo(str(self.pack), str(self.t / "backup"))
        self.assertEqual(stale, pack_identity(MF.ModelFile(str(self.pack))).hex())

    def test_transposes_a_tensor_in_another_section(self):
        pack = build_pack(self.t / "two_sections.basalt", sections={"output.weight": "dense"})
        before = MF.ModelFile(str(pack))
        digests = {n: before.sections[n][2] for n in before.names()}
        T.transpose(str(pack), r"output\.weight", str(self.t / "backup"))
        after = MF.ModelFile(str(pack))
        m = after.read("dense")
        e = json.loads(after.read("meta"))["tensors"]["output.weight"]
        self.assertEqual(m[e["offset"]:e["offset"] + e["bytes"]], transposed_bytes("output.weight"))
        self.assertNotEqual(after.sections["dense"][2], digests["dense"])
        self.assertEqual(after.sections["gguf"][2], digests["gguf"])
        for name in after.names():
            self.assertTrue(after.verify(name), name)

    def test_refuses_a_pack_whose_meta_does_not_match_its_hash(self):
        m = MF.ModelFile(str(self.pack))
        off, _size = m.section("meta")
        with open(self.pack, "r+b") as f:
            f.seek(off + 10)
            f.write(b"X")
        before = self.pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        self.assertIn("meta", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), before)

    def test_the_bytes_are_grouped_as_the_shape_declares(self):
        """A shape of [3, 5] is five rows of three values; the bytes stored as three rows of five are rewritten as
        five rows of three."""
        T.transpose(str(self.pack), r"blk\.0\.ffn_up_shexp\.weight", str(self.t / "backup"))
        raw = self.tensor_bytes("blk.0.ffn_up_shexp.weight")
        values = np.frombuffer(raw, dtype="<u2").reshape(5, 3)
        self.assertEqual(values.tolist(), np.frombuffer(stored_bytes("blk.0.ffn_up_shexp.weight"),
                                                        dtype="<u2").reshape(3, 5).T.tolist())

    def test_the_help_says_how_the_bytes_are_grouped(self):
        help_text = T.__doc__
        self.assertIn("three rows of five", help_text)
        self.assertIn("five rows of three", help_text)

    def test_a_failure_that_cannot_be_restored_is_reported(self):
        """The user must learn that the pack was not restored, and from which backup."""
        backup = self.t / "backup"
        real = T.write_at

        def failing(f, off, data):
            raise OSError("no space left on device")

        T.write_at = failing
        try:
            with self.assertRaises(OSError) as c:
                T.transpose(str(self.pack), UPCALL, str(backup))
        finally:
            T.write_at = real
        notes = getattr(c.exception, "__notes__", [])
        self.assertTrue(any("NOT restored" in n for n in notes), notes)
        self.assertTrue(any(str(backup) in n for n in notes), notes)

    def test_the_command_line_reports_the_notes(self):
        backup = self.t / "backup"
        real = T.write_at

        def failing(f, off, data):
            raise OSError("no space left on device")

        T.write_at = failing
        try:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc = T.main([str(self.pack), "--match", UPCALL, "--backup", str(backup)])
        finally:
            T.write_at = real
        self.assertEqual(rc, 2)
        self.assertIn("NOT restored", stderr.getvalue())
        self.assertIn(str(backup), stderr.getvalue())

    def test_the_undo_refuses_a_dry_run(self):
        backup = self.t / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        after = self.pack.read_bytes()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as c:
                T.main([str(self.pack), "--undo", str(backup), "--dry-run"])
        self.assertNotEqual(c.exception.code, 0)
        self.assertIn("--dry-run", stderr.getvalue())
        self.assertEqual(self.pack.read_bytes(), after)

    def test_the_undo_leaves_the_pack_alone_when_the_backup_is_broken(self):
        backup = self.t / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        after = self.pack.read_bytes()
        broken = backup / "blk.1.ffn_up_shexp.weight.bin"
        broken.write_bytes(b"\0" * broken.stat().st_size)
        with self.assertRaises(ValueError) as c:
            T.undo(str(self.pack), str(backup))
        self.assertIn("not changed", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), after)

    def test_refuses_a_tensor_without_an_offset(self):
        pack = self.t / "no_offset.basalt"
        build_pack(pack)
        m = MF.ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        del meta["tensors"]["blk.0.ffn_up_shexp.weight"]["offset"]
        raw = json.dumps(meta, separators=(",", ":")).encode()
        off, size = m.section("meta")
        with open(pack, "r+b") as f:
            f.seek(off)
            f.write(raw)
            f.write(b" " * (size - len(raw)))        # the meta keeps its size
        _rewrite_meta_digest(pack)
        before = pack.read_bytes()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = T.main([str(pack), "--match", UPCALL, "--backup", str(self.t / "backup")])
        self.assertEqual(rc, 2)
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertIn("offset", stderr.getvalue())
        self.assertEqual(pack.read_bytes(), before)

    def test_a_refusal_says_what_to_do_next(self):
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), r".*nothing_matches_this.*", str(self.t / "backup"))
        message = str(c.exception)
        self.assertIn("nothing was changed", message)
        self.assertIn("blk.0.ffn_up_shexp.weight", message)
        self.assertNotIn("--dry-run", message)
        pack = build_pack(self.t / "q8.basalt",
                          tensors={"blk.0.ffn_up_shexp.weight": ("Q8_0", [3, 5], 1)})
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), UPCALL, str(self.t / "backup"))
        message = str(c.exception)
        self.assertIn("narrow --match", message)
        self.assertNotIn("--dry-run", message)

    def test_a_refusal_for_a_meta_without_a_shape_says_nothing_was_changed(self):
        pack = build_pack(self.t / "no_shape.basalt")
        m = MF.ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        del meta["tensors"]["blk.0.ffn_up_shexp.weight"]["shape"]
        raw = json.dumps(meta, separators=(",", ":")).encode()
        off, size = m.section("meta")
        with open(pack, "r+b") as f:
            f.seek(off)
            f.write(raw)
            f.write(b" " * (size - len(raw)))
        _rewrite_meta_digest(pack)
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), UPCALL, str(self.t / "backup"))
        self.assertIn("nothing was changed", str(c.exception))

    def test_the_no_match_refusal_is_capped_and_says_why(self):
        pack = build_pack(self.t / "many.basalt",
                          tensors={f"blk.{i}.weight": ("BF16", [2, 2], i) for i in range(500)})
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), r".*nothing_matches_this.*", str(self.t / "backup"))
        message = str(c.exception)
        self.assertLess(len(message.splitlines()), 30)
        self.assertIn("whole name", message)
        self.assertIn(".*", message)
        self.assertIn("nothing was changed", message.splitlines()[0])

    def test_the_undo_says_when_the_path_is_not_a_directory(self):
        a_file = self.t / "a-file"
        a_file.write_bytes(b"not a directory")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = T.main([str(self.pack), "--undo", str(a_file)])
        self.assertEqual(rc, 2)
        self.assertIn("is not a directory", stderr.getvalue())
        self.assertNotIn("does not exist", stderr.getvalue())

    def test_the_refusal_for_a_missing_backup_names_the_flag(self):
        for backup in (None, ""):
            with self.subTest(backup=backup):
                with self.assertRaises(ValueError) as c:
                    T.transpose(str(self.pack), UPCALL, backup)
                message = str(c.exception)
                self.assertIn("backup directory is needed", message)
                self.assertIn("nothing was changed", message)

    def test_the_command_line_refuses_a_run_without_a_backup(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as c:
                T.main([str(self.pack), "--match", UPCALL])
        self.assertNotEqual(c.exception.code, 0)
        self.assertIn("--backup", stderr.getvalue())
        self.assertIn("nothing was changed", stderr.getvalue())

    def test_the_backup_directory_is_left_with_a_partial_backup_when_the_backup_fails(self):
        """The tool never removes a directory by path: it leaves the partial backup and names it."""
        real = T._write_backup
        backup = self.t / "backup"

        def failing(path, target, head, meta_raw, plan, f):
            (Path(target) / "header.bin").write_bytes(b"half a backup")
            raise OSError("no space left on device")

        T._write_backup = failing
        try:
            with self.assertRaises(OSError):
                T.transpose(str(self.pack), UPCALL, str(backup))
        finally:
            T._write_backup = real
        self.assertTrue(backup.is_dir())
        self.assertTrue((backup / "header.bin").is_file())

    def test_the_refusal_for_a_pack_that_ends_inside_a_tensor_names_the_partial_backup(self):
        pack = build_pack(self.t / "short.basalt", meta_first=True)
        m = MF.ModelFile(str(pack))
        entry = json.loads(m.read("meta"))["tensors"]["blk.1.ffn_up_shexp.weight"]
        gguf_off, _size = m.section("gguf")
        cut = gguf_off + entry["offset"] + entry["bytes"] // 2
        self.assertGreater(cut, gguf_off + entry["offset"])         # the cut is inside the tensor
        self.assertLess(cut, gguf_off + entry["offset"] + entry["bytes"])
        with open(pack, "r+b") as f:
            f.truncate(cut)
        _set_file_bytes(pack, cut)
        before = pack.read_bytes()
        backup = self.t / "backup"
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), UPCALL, str(backup))
        message = str(c.exception)
        self.assertIn("ends inside its bytes", message)
        self.assertIn("nothing was changed", message)
        self.assertIn(str(backup), message)
        self.assertEqual(pack.read_bytes(), before)

    def test_a_backup_that_fails_while_it_is_written_names_the_directory(self):
        real = T._sync

        def failing(f):
            raise OSError(28, "No space left on device")

        T._sync = failing
        backup = self.t / "backup"
        try:
            with self.assertRaises(ValueError) as c:
                T.transpose(str(self.pack), UPCALL, str(backup))
        finally:
            T._sync = real
        self.assertIn(str(backup), str(c.exception))
        self.assertIn("partial backup", str(c.exception))

    def test_a_closed_stdout_leaves_no_backup_directory(self):
        class Broken:
            """A stdout that fails: a pipe that ends (an OSError) and a closed file (a ValueError)."""

            def __init__(self, error):
                self.error = error

            def write(self, text):
                raise self.error

            def flush(self):
                pass

        backup = self.t / "backup"
        for error in (BrokenPipeError(32, "Broken pipe"), ValueError("I/O operation on closed file")):
            with self.subTest(error=type(error).__name__):
                saved = sys.stdout
                sys.stdout = Broken(error)
                try:
                    with self.assertRaises(type(error)):
                        T.transpose(str(self.pack), UPCALL, str(backup))
                finally:
                    sys.stdout = saved
                self.assertFalse(backup.exists())

    def test_a_backup_path_whose_parent_is_missing_is_created(self):
        backup = self.t / "new-parent" / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertTrue((backup / "manifest.json").is_file())

    def test_a_backup_path_with_a_trailing_separator_is_the_same_directory(self):
        backup = str(self.t / "backup") + os.sep
        T.transpose(str(self.pack), UPCALL, backup)
        self.assertTrue((self.t / "backup" / "manifest.json").is_file())

    def test_an_existing_backup_directory_is_never_replaced(self):
        backup = self.t / "backup"
        backup.mkdir()
        before = backup.stat().st_ino
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertIn("exists", str(c.exception))
        self.assertEqual(backup.stat().st_ino, before)

    def test_a_directory_that_is_not_the_tools_is_never_removed(self):
        backup = self.t / "backup"
        backup.mkdir()
        (backup / "sentinel").write_bytes(b"mine")
        with self.assertRaises(ValueError):
            T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertTrue((backup / "sentinel").exists())

    def test_every_refusal_says_nothing_was_changed(self):
        """Every refusal path says that nothing was changed."""
        q8 = build_pack(self.t / "q8.basalt", tensors={"blk.0.ffn_up_shexp.weight": ("Q8_0", [3, 5], 1)})
        one_d = build_pack(self.t / "one_d.basalt",
                           tensors=dict(TENSORS, **{"blk.0.norm.weight": ("BF16", [4], 5)}))
        parts = self.t / "parts"
        parts.mkdir()
        files = MF.resplit(str(self.pack), str(parts), 4 << 20)
        existing = self.t / "existing"
        existing.mkdir()
        cases = {
            "a type it cannot copy": (str(q8), UPCALL, str(self.t / "b1")),
            "a tensor that is not 2-D": (str(one_d), r".*norm\.weight", str(self.t / "b2")),
            "a pattern that matches nothing": (str(self.pack), r".*nothing.*", str(self.t / "b3")),
            "a pack of parts": (files[0], UPCALL, str(self.t / "b4")),
            "a backup path that exists": (str(self.pack), UPCALL, str(existing)),
            "a missing backup directory": (str(self.pack), UPCALL, None),
        }
        for what, (pack, pattern, backup) in cases.items():
            with self.subTest(what=what):
                with self.assertRaises(ValueError) as c:
                    T.transpose(pack, pattern, backup)
                self.assertIn("nothing was changed", str(c.exception), what)

    def test_the_page_says_what_the_tool_says(self):
        page = (Path(__file__).resolve().parent.parent / "docs" / "model-file.md").read_text(encoding="utf-8")
        section = page.split("## Transpose the tensors of a pack", 1)[1].split("\n## ", 1)[0]
        for phrase in ("--dry-run", "whole name", "rebuild", "discard", "an undo makes the old copy valid again"):
            self.assertIn(phrase, section, phrase)

    def test_the_success_lines_are_short(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        for line in out.getvalue().splitlines():
            if line.startswith(("backup in", "to undo:")):
                continue                      # the lines that carry a path
            self.assertLess(len(line), 100, line)

    def test_the_undo_says_when_the_path_does_not_exist(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = T.main([str(self.pack), "--undo", str(self.t / "no-such-dir")])
        self.assertEqual(rc, 2)
        self.assertIn("does not exist", stderr.getvalue())
        self.assertIn("--backup", stderr.getvalue())

    def test_the_undo_command_is_pasteable(self):
        pack = self.t / "my pack.basalt"
        build_pack(pack)
        backup = self.t / "my backup"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(pack), UPCALL, str(backup))
        command = [line for line in out.getvalue().splitlines() if line.startswith("to undo:")][-1]
        argv = shlex.split(command.split("to undo: ", 1)[1])
        self.assertTrue(os.path.isabs(argv[1]), argv[1])
        self.assertTrue(os.path.exists(argv[1]), argv[1])
        self.assertEqual(argv[2:], [str(pack), "--undo", str(backup)])
        self.assertEqual(T.main(argv[2:]), 0)

    def test_the_success_says_what_to_do_with_a_warm_copy(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(self.pack), UPCALL, str(self.t / "backup"))
        text = out.getvalue()
        self.assertIn("warm copy", text)
        self.assertIn("rebuild", text)
        self.assertIn("discard", text)
        self.assertIn("undo makes the old copy valid again", text)

    def test_an_existing_backup_directory_is_refused_before_anything_is_printed(self):
        backup = self.t / "backup"
        backup.mkdir()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(ValueError) as c:
                T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertNotIn("to transpose", out.getvalue())
        self.assertIn("nothing was changed", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_the_dry_run_says_what_it_would_do(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(self.pack), UPCALL, str(self.t / "backup"), dry_run=True)
        text = out.getvalue()
        self.assertIn("columns=3, rows=5", text)
        self.assertIn("nothing was changed", text)

    def test_the_success_says_how_to_undo(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(self.pack), r"blk\.0\.ffn_up_shexp\.weight", str(self.t / "backup"))
        text = out.getvalue()
        self.assertIn("--undo", text)
        self.assertIn("warm cop", text)
        self.assertIn("1 tensor transposed", text)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            T.transpose(str(self.pack), UPCALL, str(self.t / "backup2"))
        self.assertIn("2 tensors transposed", out.getvalue())

    def test_the_undo_says_when_the_path_is_not_a_backup(self):
        empty = self.t / "empty"
        empty.mkdir()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            rc = T.main([str(self.pack), "--undo", str(empty)])
        self.assertEqual(rc, 2)
        self.assertIn("not a backup directory", stderr.getvalue())

    def test_refuses_a_pattern_that_matches_nothing(self):
        backup = self.t / "backup"
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), r".*nothing_matches_this.*", str(backup))
        self.assertIn("no tensor", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), self.before)
        self.assertFalse(backup.exists())

    def test_refuses_a_tensor_that_is_not_2d(self):
        pack = build_pack(self.t / "one_d.basalt",
                          tensors=dict(TENSORS, **{"blk.0.norm.weight": ("BF16", [4], 5)}))
        before = pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), r".*norm\.weight", str(self.t / "backup"))
        self.assertIn("blk.0.norm.weight", str(c.exception))
        self.assertEqual(pack.read_bytes(), before)

    def test_refuses_a_tensor_it_cannot_copy(self):
        pack = build_pack(self.t / "q8.basalt",
                          tensors={"blk.0.ffn_up_shexp.weight": ("Q8_0", [3, 5], 1)})
        before = pack.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.transpose(str(pack), UPCALL, str(self.t / "backup"))
        self.assertIn("Q8_0", str(c.exception))
        self.assertEqual(pack.read_bytes(), before)

    def test_refuses_an_unwritable_backup_directory(self):
        if os.geteuid() == 0:
            self.skipTest("root writes into a directory without the write bit")
        parent = self.t / "readonly"
        parent.mkdir(mode=0o500)
        with self.assertRaises(OSError):
            T.transpose(str(self.pack), UPCALL, str(parent / "backup"))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_refuses_a_backup_path_that_is_a_file(self):
        backup = self.t / "backup"
        backup.write_bytes(b"not a directory")
        with self.assertRaises(ValueError) as c:
            T.transpose(str(self.pack), UPCALL, str(backup))
        self.assertIn("exists", str(c.exception))
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_a_failure_midway_leaves_the_pack_unchanged(self):
        backup = self.t / "backup"
        calls = []
        real = T.write_at

        def failing(f, off, data):
            calls.append(off)
            if len(calls) == 2:
                raise OSError("no space left on device")
            return real(f, off, data)

        T.write_at = failing
        try:
            with self.assertRaises(OSError):
                T.transpose(str(self.pack), UPCALL, str(backup))
        finally:
            T.write_at = real
        self.assertEqual(self.pack.read_bytes(), self.before)

    def test_refuses_a_pack_of_parts(self):
        out = self.t / "parts"
        out.mkdir()
        files = MF.resplit(str(self.pack), str(out), 4 << 20)
        self.assertGreater(len(files), 1)
        with self.assertRaises(ValueError) as c:
            T.transpose(files[0], UPCALL, str(self.t / "backup"))
        self.assertIn("parts", str(c.exception))

    def test_the_undo_refuses_a_backup_of_another_pack(self):
        backup = self.t / "backup"
        T.transpose(str(self.pack), UPCALL, str(backup))
        other = build_pack(self.t / "other.basalt", tensors={"blk.0.ffn_up_shexp.weight": ("BF16", [3, 5], 9)})
        before = other.read_bytes()
        with self.assertRaises(ValueError) as c:
            T.undo(str(other), str(backup))
        self.assertIn("bytes", str(c.exception))
        self.assertEqual(other.read_bytes(), before)

    def test_the_command_line(self):
        backup = self.t / "backup"
        self.assertEqual(T.main([str(self.pack), "--match", UPCALL, "--backup", str(backup)]), 0)
        self.assertEqual(T.main([str(self.pack), "--undo", str(backup)]), 0)
        self.assertEqual(self.pack.read_bytes(), self.before)
        self.assertEqual(T.main([str(self.pack), "--match", r".*nothing.*", "--backup", str(self.t / "b2")]), 2)


if __name__ == "__main__":
    unittest.main()
