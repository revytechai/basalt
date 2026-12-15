"""The selectable warm-tier formats (Track 2823), the converter's side of src/moe/warm_format.hpp.

The converter takes --warm-format NAME and records it in the pack metadata under WARM_FORMAT_KEY, so the warm-file
writer and the MoE expert cache read the same choice for any model. The names, key and default are checked against the
C++ header by test_warm_format.py; the bytes per 32 weights are pinned to the same values in both test suites.
"""

import argparse

WARM_FORMAT_KEY = "moe.warm_format"
DEFAULT_WARM_FORMAT = "q2a-g32-fp8"
# name -> bytes per 32 weights (MXFP4 is 17), not counting the 4-byte row scale or the outlier side list
WARM_FORMAT_BYTES_PER_32 = {
    "none": 0,
    "q2a-g32-fp8": 10,
    "q2a-g32-fp8-o0.5": 10,
    "q3a-g32-fp8": 14,
}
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


def add_warm_format_argument(parser):
    """Add --warm-format to an argparse parser (default DEFAULT_WARM_FORMAT)."""
    parser.add_argument("--warm-format", default=DEFAULT_WARM_FORMAT, type=_warm_format_arg,
                        help="warm-tier format of routed experts, recorded as %s: %s (default %s)"
                        % (WARM_FORMAT_KEY, ", ".join(sorted(WARM_FORMAT_BYTES_PER_32)), DEFAULT_WARM_FORMAT))
    return parser


def warm_format_metadata(name):
    """The pack metadata entry for a warm format."""
    return {WARM_FORMAT_KEY: parse_warm_format(name)}
