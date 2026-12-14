"""Shared steps of a checkpoint converter's build(): stage the pack beside its destination, write the tokenizer sections,
publish atomically, and clean up the staged file on any failure. Used by checkpoint_ergo.py."""
from __future__ import annotations

import pathlib

import model_sections as S


def write_tokenizer_sections(job, kv: dict, tmp: pathlib.Path) -> None:
    """Extract the tokenizer files that kv's GGUF tokenizer metadata describes into tmp/tokenizer, and store each as a
    tokenizer/<name> section, in name order."""
    import tokenizer
    tokenizer.extract_metadata(kv, tmp)
    for p in sorted(q for q in (tmp / "tokenizer").iterdir() if q.is_file()):
        job.file(f"tokenizer/{p.name}", p)


def write_staged_pack(out: pathlib.Path, force: bool, Job, die, body):
    """Stage a pack beside out, let body(job) write its sections, then publish it atomically and return the job.
    A ConvertError from body goes to die; on any failure the staged file is closed and removed, never published."""
    partial, w = S.stage_pack(out)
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
    S.publish_pack(partial, out, force)
    return job
