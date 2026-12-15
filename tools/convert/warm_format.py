"""The selectable warm-tier formats (Track 2823), the converter's side of src/moe/warm_format.hpp.

The converter takes --warm-format NAME and records it in the pack metadata under WARM_FORMAT_KEY, so the warm-file
writer and the MoE expert cache read the same choice for any model. The names, key and default are checked against the
C++ header by test_warm_format.py; the bytes per 32 weights are pinned to the same values in both test suites.
"""

import argparse

WARM_FORMAT_KEY = "moe.warm_format"
DEFAULT_WARM_FORMAT = "q2a-g32-fp8"
# DEFAULT_WARM_FORMAT is the C++ header's kDefaultWarmFormat (held equal by test_names_and_key_match_the_cpp_header)
# and the format the converter's help recommends; the converter itself has no default: no flag, no key, no warm tier.
# name -> bytes per 32 weights (MXFP4 is 17), not counting the 4-byte row scale or the outlier side list
WARM_FORMAT_BYTES_PER_32 = {
    "none": 0,
    "q2a-g32-fp8": 10,
    "q2a-g32-fp8-o0.5": 10,
    "q3a-g32-fp8": 14,
}
# The model families whose loader reads WARM_FORMAT_KEY (src/moe's generic expert cache); --warm-format elsewhere is a
# usage error, so a pack never carries a key nothing reads.  A family joins when its loader reads the key.
WARM_FORMAT_READERS = ("ergo",)
REFUSED = {"q2": "the E8M0 2-bit tier (q2) was rejected (real-expert cosine about 0.4-0.75); use q2a-g32-fp8"}


def parse_warm_format(name):
    """Return name if it is a warm format; raise ValueError naming the choices otherwise."""
    if name in WARM_FORMAT_BYTES_PER_32:
        return name
    why = REFUSED.get(name, "unknown warm format %r" % (name,))
    raise ValueError("%s; choose one of %s" % (why, ", ".join(sorted(WARM_FORMAT_BYTES_PER_32))))


def _warm_format_arg(name):
    try:
        return parse_warm_format(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def add_warm_format_argument(parser, default=DEFAULT_WARM_FORMAT):
    """Add --warm-format to an argparse parser.  default None (the converter's): no flag records no key, and the
    loader then runs with no warm tier, so lower precision is opt-in."""
    names = ", ".join(sorted(WARM_FORMAT_BYTES_PER_32))
    if default is None:
        told = ("no default: without this flag no key is written and there is no warm tier; %s is recommended"
                % DEFAULT_WARM_FORMAT)
    else:
        told = "default %s" % default
    parser.add_argument("--warm-format", default=default, type=_warm_format_arg, metavar="NAME",
                        help="warm-tier format of routed experts, recorded as %s: %s (%s)" % (WARM_FORMAT_KEY, names, told))
    return parser


def apply_warm_format(kv, name):
    """Record warm format name (already parsed by the flag) in the pack's key-values kv; None records nothing."""
    if name is not None:
        kv[WARM_FORMAT_KEY] = name


NO_CHECKPOINT = "no --checkpoint"         # warm_format_input's words for it; check_warm_format_target keys on them


def warm_format_input(checkpoint, sections_from, model_type_of):
    """What --warm-format was given with, for check_warm_format_target: (model type or None, plain words for it).
    model_type_of(Path) reads a checkpoint directory's model type; a config.json that cannot be read is named as such
    rather than raised, so the usage error comes first."""
    import pathlib
    if sections_from:
        return None, "--sections-from (an existing pack's sections)"
    if not checkpoint:
        return None, NO_CHECKPOINT
    if not pathlib.Path(checkpoint).is_dir():
        return None, "a --checkpoint that is not a directory (%s)" % checkpoint
    try:
        mt = model_type_of(pathlib.Path(checkpoint))
    except (OSError, ValueError) as e:   # unreadable, not JSON (or not UTF-8), not an object
        return None, "a checkpoint whose config.json cannot be read (%s: %s)" % (pathlib.Path(checkpoint) / "config.json", e)
    return mt, ("a checkpoint of model_type %s" % mt) if mt else "a checkpoint with no model_type in config.json"


def check_warm_format_target(a, ap, model_type, given):
    """--warm-format only for a model family whose loader reads the key (WARM_FORMAT_READERS)."""
    if a.warm_format is None or model_type in WARM_FORMAT_READERS:
        return
    readers = ", ".join(WARM_FORMAT_READERS)
    if model_type is None and not getattr(a, "sections_from", None) and given == NO_CHECKPOINT:
        ap.error("--warm-format goes with --checkpoint DIR of a model that reads %s (%s); add --checkpoint"
                 % (WARM_FORMAT_KEY, readers))
    if model_type is None and not getattr(a, "sections_from", None):
        # the model could not be told (no checkpoint, a bad path, an unreadable config.json): the flag may be right
        ap.error("--warm-format only works with a checkpoint of a model that reads %s (%s), and convert.py could not "
                 "tell which model this is: it was given %s; fix the checkpoint path or its config.json"
                 % (WARM_FORMAT_KEY, readers, given))
    ap.error("--warm-format applies only to a --checkpoint of a model that reads %s (models that read it: %s); "
             "it was given %s; remove --warm-format" % (WARM_FORMAT_KEY, readers, given))


def recorded_note(name, dry_run=False):
    """The line a conversion prints once it records a warm format (None when no flag was given): the key alone gives
    no warm tier; the pack runs without one until a warm copy is written."""
    if name is None:
        return None
    done = "would record" if dry_run else "recorded"
    if name == "none":
        return ("%s %s=none; this pack has no warm tier and the copy pass refuses to write one (to leave the choice open, "
                "convert without --warm-format)" % (done, WARM_FORMAT_KEY))
    return ("%s %s=%s; the pack runs without a warm tier until a warm copy is written; no command writes one yet "
            "(library function write_warm_copy; see basalt(5))" % (done, WARM_FORMAT_KEY, name))


def warm_format_metadata(name):
    """The pack metadata entry for a warm format."""
    return {WARM_FORMAT_KEY: parse_warm_format(name)}
