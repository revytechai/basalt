"""Parity of tools/convert/ergo_reference.py with transformers' ErgoForCausalLM on a tiny random model: the torch
model's weights are quantized to MXFP4 and written as a real Ergo checkpoint (the released tensor names, U8 paired
nibbles and U8 E8M0 scales), the dequantized values are loaded back into the torch model so both sides run the same
weights, convert.py turns the checkpoint into a pack, and the reference forward's logits are compared with the model's
over a sequence longer than the sliding window (three layers: a dense sliding one, a global MoE one, a sliding MoE one).
Skipped without torch or a transformers that has neither Ergo nor its MXFP4 dequantizer.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import ergo_reference as R  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402
from test_checkpoint_ergo import (FP4, GLOBAL_EVERY, N_LAYERS, WIN, expected_values, mini_config,  # noqa: E402
                                  write_mini_tokenizer)
from test_checkpoint_ernie55 import write_safetensors  # noqa: E402

try:
    import torch
    from transformers import ErgoConfig, ErgoForCausalLM
    from transformers.integrations.mxfp4 import _convert_moe_packed_tensors
    WHY = ""
except ImportError as e:      # no torch, or a transformers without Ergo and its MXFP4 dequantizer
    torch = None
    WHY = f"needs torch and a transformers with Ergo ({e})"

TOKENS = [5, 17, 260, 3, 128, 64, 200, 31, 288, 7, 140, 259]      # 12 tokens: longer than the window of 8
# The reference rounds each BF16 branch product once and transformers accumulates in float32 and rounds too, so the two
# agree to a few BF16 steps: at most 2% of the largest logit, which is a few BF16 steps on that logit (0.6% each, and
# one step in one intermediate moves the logits by 0.75% here) and far below any structural difference (a wrong
# window, a swapped nibble or a misrouted token moves them by tens of percent).
TOLERANCE = 0.02
BF16_PARAMS = ("qkv_proj.weight", "o_proj.weight", "up_proj", "up_proj.weight", "down_proj", "down_proj.weight",
               "lm_head.weight")
GLOBAL_MAP = {"model.embed_tokens.weight": "tok_embeddings.weight", "lm_head.weight": "output.weight",
              "model.norm.weight": "norm.weight"}
LAYER_MAP = {
    "self_attn.qkv_proj.weight": "attention.wqkv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "self_attn.q_norm.weight": "attention.q_norm.weight",
    "self_attn.k_norm.weight": "attention.k_norm.weight",
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm.weight": "post_ffn_norm.weight",
    "attention_residual_gate.weight": "post_attention_residual.scale",
    "feedforward_residual_gate.weight": "post_ffn_residual.scale",
    "mlp.up_proj.weight": "feed_forward.up.weight",
    "mlp.down_proj.weight": "feed_forward.down.weight",
    "mlp.gate.linear.weight": "feed_forward.gate_kernel",
    "mlp.gate.e_score_correction_bias": "feed_forward.router_bias",
    "mlp.experts.post_expert_norm.weight": "feed_forward.expert_output_norm.scale",
    "mlp.shared_experts.up_proj.weight": "feed_forward.shared_up_proj",
    "mlp.shared_experts.down_proj.weight": "feed_forward.shared_down_proj",
    "mlp.shared_experts.norm.weight": "feed_forward.shared_expert_output_norm.scale",
}


def quantize_mxfp4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float64 values [rows, cols] -> the checkpoint's MXFP4 form: codes [rows, cols // 2] (value 2i in the low nibble,
    2i + 1 in the high one) and E8M0 scales [rows, cols // 32], one per 32 values: the exponent that brings the largest
    magnitude within 6, then the nearest E2M1 code."""
    rows, cols = x.shape
    b = x.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    e = np.clip(np.ceil(np.log2(np.maximum(amax, 1e-30) / 6.0)).astype(np.int32), -127, 127)
    v = b / np.ldexp(1.0, e)[..., None]
    idx = np.abs(v[..., None] - FP4).argmin(axis=-1).reshape(rows, cols)
    return (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8), (e + 127).astype(np.uint8)


def build_model(seed: int):
    """A tiny random ErgoForCausalLM in the released checkpoint's dtypes: BF16 projections, FP32 norms, gates, router
    and embedding. The embedding and the router hold BF16-representable values, which is what the pack stores."""
    torch.manual_seed(seed)
    cfg = ErgoConfig(hidden_size=64, num_hidden_layers=N_LAYERS, num_attention_heads=4, num_key_value_heads=2,
                     first_dense_intermediate_size=128, num_dense_blocks=1, moe_intermediate_size=32,
                     shared_intermediate_size=64, num_experts=4, num_experts_per_tok=2, vocab_size=289,
                     max_position_embeddings=1024, rms_norm_eps=1e-12, sliding_window=WIN,
                     global_attention_every_n_layers=GLOBAL_EVERY,
                     rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    cfg._attn_implementation = "eager"
    model = ErgoForCausalLM(cfg)
    gen = torch.Generator().manual_seed(seed + 1)
    for name, p in model.named_parameters():
        w = torch.empty(p.shape, dtype=torch.float32).normal_(0.0, 0.1, generator=gen)
        if name.endswith(BF16_PARAMS):
            p.data = w.to(torch.bfloat16)
        elif name.endswith(("embed_tokens.weight", "gate.linear.weight")):
            p.data = w.to(torch.bfloat16).float()
        elif "norm" in name:
            p.data = 1.0 + w
        else:
            p.data = w
    for name, buf in model.named_buffers():
        if name.endswith("e_score_correction_bias"):
            buf.data = torch.empty(buf.shape, dtype=torch.float32).normal_(0.0, 0.1, generator=gen)
    model.eval()
    return model


def quantize_experts(model) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    """Round every routed expert to MXFP4 in the checkpoint's orientation and load the dequantized values back into
    the model, read back through transformers' own MXFP4 dequantizer (so the nibble order is the reference's)."""
    out = {}
    for name, p in model.named_parameters():
        m = re.fullmatch(r"model\.layers\.(\d+)\.mlp\.experts\.(up_proj|down_proj)", name)
        if not m:
            continue
        layer, which = int(m.group(1)), m.group(2)
        w = p.data.to(torch.bfloat16).float().numpy().astype(np.float64).transpose(0, 2, 1)   # [E, rows, cols]
        pairs = [quantize_mxfp4(w[e]) for e in range(w.shape[0])]
        codes = np.stack([c for c, _ in pairs])
        scales = np.stack([s for _, s in pairs])
        deq = _convert_moe_packed_tensors(torch.from_numpy(codes.reshape(*codes.shape[:2], codes.shape[2] // 16, 16)),
                                          torch.from_numpy(scales), dtype=torch.bfloat16)
        for e in range(w.shape[0]):
            np.testing.assert_array_equal(deq[e].float().numpy().T, expected_values(codes[e], scales[e]),
                                          f"layer {layer} expert {e} {which}: transformers reads other values")
        p.data = deq
        out[(layer, which)] = (codes, scales)
    return out


def write_checkpoint(root: pathlib.Path, model, experts: dict) -> None:
    """The model as the released checkpoint: config.json, the tokenizer files and a safetensors shard under the real
    tensor names, the experts as U8 codes and scales."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(mini_config()), encoding="utf-8")
    (root / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": 2, "eos_token_id": [1, 248], "pad_token_id": 0, "temperature": 1.0, "top_p": 0.99}),
        encoding="utf-8")
    (root / "README.md").write_text(
        "---\nlicense: other\nlicense_name: amazon-ergo-open-weight-license\n---\n# tiny ergo\n", encoding="utf-8")
    write_mini_tokenizer(root)
    t: dict[str, tuple[str, np.ndarray]] = {}
    for name, tensor in model.state_dict().items():
        if name in GLOBAL_MAP:
            key = GLOBAL_MAP[name]
            # the embedding is F32 in the checkpoint (the pack rounds it to BF16); the head and the final norm keep
            # the model's own dtype
            t[key] = ("F32", tensor.float().numpy()) if key == "tok_embeddings.weight" else _entry(tensor)
            continue
        m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
        layer, sub = int(m.group(1)), m.group(2)
        if sub in ("mlp.experts.up_proj", "mlp.experts.down_proj"):
            which = sub.rsplit(".", 1)[1]
            codes, scales = experts[(layer, which)]
            t[f"layers.{layer}.feed_forward.{which}"] = ("U8", codes)
            t[f"layers.{layer}.feed_forward.{which}_scale"] = ("U8", scales)
            continue
        key = f"layers.{layer}.{LAYER_MAP[sub]}"
        if key.endswith("gate_kernel"):
            # the model's float32 router, as the checkpoint stores it: BF16, [in, out]
            t[key] = ("BF16", tensor.to(torch.bfloat16).view(torch.uint16).numpy().T)
        else:
            t[key] = _entry(tensor)
    write_safetensors(root / "model-00001-of-00001.safetensors", t)


def _entry(tensor) -> tuple[str, np.ndarray]:
    """A model tensor as the checkpoint stores it: a BF16 tensor as its bits, a float32 one as float32."""
    if tensor.dtype == torch.bfloat16:
        return "BF16", tensor.view(torch.uint16).numpy()
    return "F32", tensor.float().numpy()


class TestErgoParity(unittest.TestCase):
    @needs_regex
    @unittest.skipIf(torch is None, WHY)
    def test_reference_matches_transformers(self):
        kinds = ["global" if (l + 1) % GLOBAL_EVERY == 0 else "sliding" for l in range(N_LAYERS)]
        self.assertIn("global", kinds)
        self.assertIn("sliding", kinds)
        self.assertGreater(len(TOKENS), WIN)
        # transformers' multi-threaded BF16 kernels are not reproducible from run to run here (the same model twice
        # differed by a fifth of the logit scale), so the comparison runs on one thread.
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        model = build_model(7)
        experts = quantize_experts(model)
        self.assertEqual(len(experts), 2 * (N_LAYERS - 1))
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "tiny-ergo.basalt"
            write_checkpoint(root, model, experts)
            proc = subprocess.run(
                [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out),
                 "--workers", "2"], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            got = R.ErgoReference(out).forward(TOKENS)
        with torch.no_grad():
            want = model(input_ids=torch.tensor([TOKENS])).logits[0].float().numpy()
        self.assertEqual(got.shape, want.shape)
        diff, scale = float(np.abs(got - want).max()), float(np.abs(want).max())
        print(f"ergo parity: max|diff| {diff:.3e}, max|logit| {scale:.3e}, relative {diff / scale:.3e}, "
              f"logit std {float(want.std()):.3e}", flush=True)
        self.assertLess(diff, TOLERANCE * scale)


if __name__ == "__main__":
    unittest.main()
