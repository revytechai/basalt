"""Shared steps of a checkpoint converter's build(): stage the pack beside its destination, write the tokenizer sections,
publish atomically, and clean up the staged file on any failure; plus the meta's tensor table and source list.
Used by checkpoint_ergo.py, checkpoint_ernie55.py, checkpoint_gemma4.py, checkpoint_inkling2.py, checkpoint_qwen35.py and
convert_sources.py."""
from __future__ import annotations

import pathlib

import model_sections as S


def tensor_entries(tensors, names, offsets) -> dict:
    """The meta's tensor table: one entry per name, in name order, each naming the tensor's type, shape, byte count and
    offset in the gguf section. `tensors` maps a name to a tensor with type_name, type_id, ne and expected_bytes()."""
    names, offsets = list(names), list(offsets)
    if len(names) != len(offsets):
        raise ValueError(f"tensor table: {len(names)} names, {len(offsets)} offsets")
    if len(set(names)) != len(names):
        raise ValueError("tensor table: a name appears twice")
    out = {}
    for n, off in zip(names, offsets):
        t = tensors[n]
        out[n] = {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.ne],
                  "bytes": t.expected_bytes(), "offset": off}
    return out


def source_records(files, fingerprint) -> list:
    """The meta's source list: one record per file, in file order, naming the file, its size and its fingerprint."""
    return [{"path": p.name, "size": p.stat().st_size,
             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in files]


def write_tokenizer_sections(job, kv: dict, tmp: pathlib.Path) -> None:
    """Extract the tokenizer files that kv's GGUF tokenizer metadata describes into tmp/tokenizer, and store each as a
    tokenizer/<name> section, in name order."""
    import tokenizer
    tokenizer.extract_metadata(kv, tmp)
    for p in sorted(q for q in (tmp / "tokenizer").iterdir() if q.is_file()):
        job.file(f"tokenizer/{p.name}", p)


def write_staged_pack(out: pathlib.Path, force: bool, Job, die, body, size_pass=None):
    """Stage a pack beside out, let body(job) write its sections, then publish it atomically and return the job.
    A ConvertError from body goes to die; on any failure the staged file is closed and removed, never published."""
    partial, w = S.stage_pack(out, size_pass)
    job = Job(w)
    ok = False
    try:
        body(job)
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    try:
        S.publish_pack(partial, out, force, size_pass)
    except BaseException:
        try:
            partial.unlink(missing_ok=True)   # a failed publish leaves no staged file either
        except OSError:
            pass                              # the publish error is the one to report
        raise
    return job


def write_expert_payload(job, experts, pool) -> None:
    """The experts section, then its layout."""
    job.chunks("experts", experts.chunks(pool), experts.total)   # its size declared: refused before it is read
    job.bytes("experts.layout", experts.layout_text())


def is_q8_0(info) -> bool:
    """The default streamed-tensor rule: a Q8_0 tensor is streamed from its chunks."""
    return info.type_name == "Q8_0"


def gguf_parts(plan, pool, streamed=is_q8_0) -> tuple[list, list[str]]:
    """The gguf section's parts in plan order: a tensor for which streamed(info) holds as a Stream of its declared size
    (its chunks are read by the writer), any other as its float bytes; and the tensor names in the same order."""
    from model_file import Stream
    parts, names = [], []
    for n, info in plan.tensors.items():
        if streamed(info):
            parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)))
        else:
            data = plan.float_bytes(n)
            if len(data) != info.expected_bytes():
                raise S.ConvertError(f"{n}: {len(data)} bytes, its table entry says {info.expected_bytes()}")
            parts.append(data)
        names.append(n)
    return parts, names
