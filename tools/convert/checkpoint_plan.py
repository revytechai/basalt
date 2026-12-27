"""convert.py's way from a checkpoint folder to its builder: what the checkpoint is, the size pass (--dry-run), and the MoE
checkpoints that take no drafter or head."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file
import model_sections as S  # noqa: E402
from convert_job import Job, die, fingerprint  # noqa: E402


def checkpoint_model_type(d: Path) -> str | None:
    """The `model_type` of a checkpoint directory's config.json (None when it has none)."""
    cfg = d / "config.json"
    if not cfg.is_file():
        return None
    c = json.loads(cfg.read_text(encoding="utf-8"))
    if not isinstance(c, dict):
        raise ValueError(f"{cfg}: not a JSON object")
    return c.get("model_type")


def plan_only(build, a, die) -> None:
    """Run a checkpoint builder in a size pass (nothing is written) and print its size plan; a section one part
    cannot hold is refused, as a real conversion would refuse it before writing. `build` takes the size pass."""
    import size_pass
    import uuid
    real_out = Path(a.out)
    # A size pass writes nothing; point it at a name no file has anyway, so a builder that ignored the size pass
    # could never touch the real output, and --force is safe to set (an existing output is not in the way).
    a.out = str(real_out.with_name(f".{real_out.name}.{uuid.uuid4().hex}.dryrun"))
    a.force = True
    sp = size_pass.SizePass(a.part_limit_bytes)
    error = None
    try:
        build(sp)
    except (S.ConvertError, ValueError) as e:
        error = str(e)
    finally:
        stray, a.out = Path(a.out), str(real_out)
    if stray.exists():
        stray.unlink()
        die("internal error: the converter wrote a pack during --dry-run (it was removed)")
    refusal = sp.refusal()
    # The pass stopped early: what it recorded is no plan, so no verdict (an empty pass refuses, so check it too).
    if error and (not refusal or sp.empty()):
        die(f"size plan incomplete: {error}")
    size_pass.print_size_plan(size_pass.large_sections(list(sp.sizes)), sp.limit, refusal, sp.unknown)
    if refusal:
        die(refusal)


def build_or_plan(build, a, die) -> None:
    """Run a checkpoint builder; with --dry-run it runs in a size pass (nothing written) and prints the plan.
    `build` takes the size pass: the one of this pass, or None for a real build."""
    if getattr(a, "dry_run", False):
        plan_only(build, a, die)
        return
    build(None)


def _ernie55_builder():
    import checkpoint_ernie55
    return checkpoint_ernie55


def _ergo_builder():
    import checkpoint_ergo
    return checkpoint_ergo


# checkpoint model_type -> converter module (imported on use) for MoE checkpoints that take no drafter or head
PLAIN_MOE_BUILDERS = {"ernie5_5_moe": _ernie55_builder, "ergo": _ergo_builder}


def build_plain_moe(a, ap, model_type) -> None:
    """Build the checkpoint of a PLAIN_MOE_BUILDERS type; ergo plans its two large sections itself, the others run under build_or_plan."""
    if a.drafter or a.head:
        ap.error("--drafter and --head go with a qwen35 checkpoint")
    builder = PLAIN_MOE_BUILDERS[model_type]()
    if model_type == "ergo":      # ergo's own up-front size pass (it plans its two large sections)
        builder.build(a, Job, fingerprint, die)
    else:
        build_or_plan(lambda sp: builder.build(a, Job, fingerprint, die, size_pass=sp), a, die)
