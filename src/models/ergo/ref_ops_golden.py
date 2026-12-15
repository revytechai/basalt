"""Golden inputs and expected outputs for src/models/ergo/ref_ops_test.cpp (Amazon Ergo, CPU reference ops).

Small deterministic inputs (numpy seed 7) for one routed expert, a router and the scalar ops, run through the
numpy reference of tools/convert/ergo_reference.py and tools/convert/checkpoint_ernie55.py, printed as the C++
array literals the test pastes in.  Run from the repo root:  uv run --frozen python src/models/ergo/ref_ops_golden.py
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "convert"))

from checkpoint_ernie55 import MXFP4_VALUES, mxfp4_dequant  # noqa: E402
from ergo_reference import bf16, relu2, residual_gate, rms_norm  # noqa: E402

HIDDEN, FF, N_EXPERT, TOP_K = 64, 96, 16, 4
SCALING, EPS = 2.0, 1e-6
UP_ROW = HIDDEN // 32 * 17      # one MXFP4 row of the up matrix
DN_ROW = FF // 32 * 17          # one MXFP4 row of the down matrix
TIE_EXPERT, TIE_TOP_K = 6, 3

# the E2M1 code table the engine's own table has to equal, nibble for nibble
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def build() -> dict:
    rng = np.random.default_rng(7)
    blob = rng.integers(0, 256, size=FF * UP_ROW + HIDDEN * DN_ROW, dtype=np.uint8)
    blob[::17] = rng.integers(120, 131, size=blob.size // 17, dtype=np.uint8)   # the E8M0 scale bytes
    x = bf16(rng.standard_normal(HIDDEN)).astype(np.float32)                    # what the reference hands an expert
    out_norm = rng.standard_normal(HIDDEN).astype(np.float32)
    logits = rng.uniform(-4.0, 4.0, N_EXPERT).astype(np.float32)
    bias = rng.uniform(-0.5, 0.5, N_EXPERT).astype(np.float32)

    up = mxfp4_dequant(blob[:FF * UP_ROW], HIDDEN)        # [ff, hidden]
    dn = mxfp4_dequant(blob[FF * UP_ROW:], FF)            # [hidden, ff]
    xd, on = x.astype(np.float64), out_norm.astype(np.float64)

    # one routed expert, ErgoReference.moe's inner loop
    y = relu2(bf16(xd @ up.T.astype(np.float64)))
    z = bf16(y @ dn.T.astype(np.float64))
    expert = bf16(rms_norm(z, on, EPS))

    scores = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    order = np.argsort(-(scores + bias.astype(np.float64)), kind="stable")[:TOP_K]
    picked = scores[order]
    weights = bf16(picked / (picked.sum() + 1e-20) * SCALING)

    # a router whose top-k is three experts with the same score and bias: the stable order is the index order
    tie_logits = np.array([0.5, 1.0, 1.0, -2.0, 1.0, 0.25], np.float32)
    tie_bias = np.array([0.0, 0.125, 0.125, 0.0, 0.125, 0.0], np.float32)
    tie_scores = 1.0 / (1.0 + np.exp(-tie_logits.astype(np.float64)))
    tie_order = np.argsort(-(tie_scores + tie_bias.astype(np.float64)), kind="stable")[:TIE_TOP_K]
    tie_picked = tie_scores[tie_order]
    tie_weights = bf16(tie_picked / (tie_picked.sum() + 1e-20) * SCALING)

    gate_branch = np.tile(np.array([1.5, -2.0, 0.25]), 3)
    gate_residual = np.tile(np.array([0.75, 3.0, -1.25]), 3)
    gate_w = np.repeat(np.array([-3.0, 0.0, 3.0]), 3)

    tie = np.nextafter(1.00390625, 2.0)                    # one double step above and below a BF16 tie
    bf16_in = np.array([0.0, 1.0, 1.00390625, tie, np.nextafter(1.00390625, 0.0), 1.01171875, -1.00390625,
                        -1.01171875, 0.1, -3.7, 1.5, 2.5, 1e-40, -1e-40, 1e300, -1e300])

    return {
        "blob": blob, "x": x, "out_norm": out_norm, "logits": logits, "bias": bias,
        "up": up, "dn": dn, "expert": expert, "rms": rms_norm(xd, on, EPS),
        "order": order, "weights": weights,
        "tie_logits": tie_logits, "tie_bias": tie_bias, "tie_order": tie_order, "tie_weights": tie_weights,
        "gate_branch": gate_branch, "gate_residual": gate_residual, "gate_w": gate_w,
        "gate": residual_gate(gate_branch, gate_residual, gate_w),
        "relu2_in": np.array([-3.0, -0.5, 0.0, 0.25, 1.0, 2.5, 1e-10, 1e-8]),
        "relu2": relu2(np.array([-3.0, -0.5, 0.0, 0.25, 1.0, 2.5, 1e-10, 1e-8])),
        "bf16_in": bf16_in, "bf16": bf16(bf16_in),
    }


def lit(v) -> str:
    """A C++ double literal that reads back as exactly the same double."""
    v = float(v)
    if math.isnan(v):
        return "NAN"
    if math.isinf(v):
        return "INFINITY" if v > 0 else "-INFINITY"
    return repr(v)


def lit_f32(v) -> str:
    """A C++ float literal that reads back as exactly the same float (numpy's shortest float32 spelling)."""
    return str(np.float32(v)) + "f"


def emit(decl: str, values, f32: bool = False, width: int = 110) -> None:
    items = [lit_f32(v) if f32 else lit(v) for v in np.asarray(values).reshape(-1)]
    per_line = max(1, (width - 4) // (max(len(i) for i in items) + 2))
    print(f"static const {decl}[{len(items)}] = {{")
    for i in range(0, len(items), per_line):
        print("    " + ", ".join(items[i:i + per_line]) + ",")
    print("};")


def emit_int(decl: str, values) -> None:
    items = [str(int(v)) for v in np.asarray(values).reshape(-1)]
    print(f"static const {decl}[{len(items)}] = {{" + ", ".join(items) + "};")


def emit_bytes(decl: str, values, per_line: int = 16) -> None:
    items = [f"0x{int(b):02x}" for b in np.asarray(values).reshape(-1)]
    print(f"static const {decl}[{len(items)}] = {{")
    for i in range(0, len(items), per_line):
        print("    " + ", ".join(items[i:i + per_line]) + ",")
    print("};")


def main() -> None:
    g = build()
    assert np.array_equal(MXFP4_VALUES, E2M1), "the E2M1 table is not the checkpoint's MXFP4_VALUES"
    assert g["up"].shape == (FF, HIDDEN) and g["dn"].shape == (HIDDEN, FF)
    print(f"// hidden={HIDDEN} ff={FF} n_expert={N_EXPERT} top_k={TOP_K} scaling={SCALING!r} eps={EPS!r}")
    print(f"static constexpr int kHidden = {HIDDEN}, kFf = {FF}, kNExpert = {N_EXPERT}, kTopK = {TOP_K};")
    print(f"static constexpr int kTieExpert = {TIE_EXPERT}, kTieTopK = {TIE_TOP_K};")
    print(f"static constexpr double kScaling = {SCALING!r}, kEps = {EPS!r};")
    # the expert blob is too large to paste: written as raw bytes beside the test (ref_ops_test.cpp load_blob)
    (pathlib.Path(__file__).resolve().parent / "testdata" / "ref_ops_blob.bin").write_bytes(g["blob"].tobytes())
    print(f"    static constexpr int kBlobBytes = {g['blob'].size};")
    emit("float kX", g["x"], f32=True)
    emit("float kOutNorm", g["out_norm"], f32=True)
    emit("float kLogits", g["logits"], f32=True)
    emit("float kBias", g["bias"], f32=True)
    emit("double kBf16In", g["bf16_in"])
    emit("double kBf16Want", g["bf16"])
    emit("double kRelu2In", g["relu2_in"])
    emit("double kRelu2Want", g["relu2"])
    emit("double kGateBranch", g["gate_branch"])
    emit("double kGateResidual", g["gate_residual"])
    emit("double kGateW", g["gate_w"])
    emit("double kGateWant", g["gate"])
    emit_int("int kRouteIdx", g["order"])
    emit("double kRouteWeight", g["weights"])
    emit("float kTieLogits", g["tie_logits"], f32=True)
    emit("float kTieBias", g["tie_bias"], f32=True)
    emit_int("int kTieIdx", g["tie_order"])
    emit("double kTieWeight", g["tie_weights"])
    emit("float kUpRow0", g["up"][0], f32=True)
    emit("float kUpRowLast", g["up"][-1], f32=True)
    emit("float kDnRow0", g["dn"][0], f32=True)
    emit("float kDnRowLast", g["dn"][-1], f32=True)
    emit("double kRmsWant", g["rms"])
    emit("double kExpertWant", g["expert"])


if __name__ == "__main__":
    with np.errstate(over="ignore", invalid="ignore"):
        main()
