"""End-to-end tests for tools/convert/checkpoint_ergo.py: builds a synthetic mini Amazon Ergo checkpoint (layer 0 dense,
layers 1-2 MoE with MXFP4 experts, the real tensor names, a SentencePiece-style tokenizer), runs convert.py
--checkpoint, and checks every section, tensor shape and type, the bit-exact MXFP4 repack, the 4096-byte expert blobs
and layout lines, the router transpose, the F32 -> BF16 embedding, --core-q8, and the error paths.
"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import types
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_ergo as G  # noqa: E402
import model_sections as S  # noqa: E402
import model_file as M  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402
from test_checkpoint_ernie55 import dequant_q8_0, write_safetensors  # noqa: E402

H, FF_DENSE, FF_EXP, FF_SHARED = 64, 128, 32, 96   # FF_SHARED != H: an orientation slip changes the shape
N_EXP, TOP_K, N_LAYERS, N_DENSE = 4, 2, 3, 1
NH, NKV, HD = 4, 2, 16
WIN, GLOBAL_EVERY = 8, 2
BLOB_ALIGN = 4096
EPS, THETA = 1e-12, 1e6
VOCAB = 256 + 5 + 28          # 256 byte-fallback tokens, 5 special tokens, 28 pieces
FP4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def mini_config() -> dict:
    return {
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "hidden_size": H,
        "num_hidden_layers": N_LAYERS,
        "num_attention_heads": NH,
        "num_key_value_heads": NKV,
        "head_dim": HD,
        "first_dense_intermediate_size": FF_DENSE,
        "num_dense_blocks": N_DENSE,
        "intermediate_size": FF_EXP,
        "moe_intermediate_size": FF_EXP,
        "shared_intermediate_size": FF_SHARED,
        "num_experts": N_EXP,
        "num_experts_per_tok": TOP_K,
        "moe_routed_scaling_factor": 8 ** 0.5,
        "moe_routing_method": "sigmoid_topk",
        "moe_load_balance_strategy": "deepseek",
        "moe_expert_output_rms_norm": True,
        "max_position_embeddings": 1024,
        "rms_norm_eps": EPS,
        "rope_theta": THETA,
        "local_attention_window": WIN,
        "global_attention_every_n_layers": GLOBAL_EVERY,
        "global_attention_scale": None,
        "vocab_size": VOCAB,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "quantization_config": {"quant_method": "mxfp4"},
    }


def write_mini_tokenizer(root: pathlib.Path) -> None:
    """A SentencePiece-style BPE like Ergo's (normalizer: space -> U+2581, byte fallback, no pre-tokenizer)."""
    vocab = {f"<0x{b:02X}>": b for b in range(256)}
    added = [{"id": 256 + i, "content": t, "special": True}
             for i, t in enumerate(("<pad>", "<eos>", "<bos>", "<unk>", "<ctrl100>"))]
    for a in added:
        vocab[a["content"]] = a["id"]
    base = ["\u2581", "a", "b", "c", "d", "e", "f"]
    pieces, merges = list(base), []
    for left in base:
        for right in ("a", "b", "c"):
            pieces.append(left + right)
            merges.append([left, right])
    for i, p in enumerate(pieces):
        vocab[p] = 261 + i
    assert len(vocab) == VOCAB
    (root / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "added_tokens": added,
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "model": {"type": "BPE", "byte_fallback": True, "vocab": vocab, "merges": merges},
    }), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<bos>", "eos_token": "<ctrl100>", "pad_token": "<pad>", "unk_token": "<unk>",
        "add_bos_token": False,
    }), encoding="utf-8")


def f32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    """float32 values rounded to nearest even BF16, as u16 codes."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def make_mini_checkpoint(root: pathlib.Path, rng: np.random.Generator):
    """Write a mini Ergo checkpoint; returns (config, reference values by tensor name, the safetensors dict)."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = mini_config()
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "generation_config.json").write_text(json.dumps(
        {"bos_token_id": 2, "eos_token_id": [1, 248], "pad_token_id": 0, "temperature": 1.0, "top_p": 0.99}),
        encoding="utf-8")
    (root / "README.md").write_text(
        "---\nlicense: other\nlicense_name: amazon-ergo-open-weight-license\n---\n# mini ergo\n", encoding="utf-8")
    write_mini_tokenizer(root)

    ref: dict[str, np.ndarray] = {}
    t: dict[str, tuple[str, np.ndarray]] = {}

    def add_bf16(name: str, shape):
        x = rng.normal(0, 0.25, size=shape).astype(np.float32)
        b = f32_to_bf16_rne(x)
        t[name] = ("BF16", b)
        ref[name] = S._bf16_to_f32(b)

    def add_f32(name: str, shape):
        x = rng.normal(0, 0.25, size=shape).astype("<f4")
        t[name] = ("F32", x)
        ref[name] = x

    add_f32("tok_embeddings.weight", (VOCAB, H))      # F32 in the checkpoint, BF16 in the pack
    add_bf16("output.weight", (VOCAB, H))
    add_f32("norm.weight", (H,))

    for l in range(N_LAYERS):
        p = f"layers.{l}."
        add_bf16(p + "attention.wqkv.weight", ((NH + 2 * NKV) * HD, H))
        add_bf16(p + "attention.wo.weight", (H, NH * HD))
        add_f32(p + "attention.q_norm.weight", (HD,))
        add_f32(p + "attention.k_norm.weight", (HD,))
        add_f32(p + "attention_norm.weight", (H,))
        add_f32(p + "post_attention_norm.weight", (H,))
        add_f32(p + "ffn_norm.weight", (H,))
        add_f32(p + "post_ffn_norm.weight", (H,))
        add_f32(p + "post_attention_residual.scale", (H,))
        add_f32(p + "post_ffn_residual.scale", (H,))
        if l < N_DENSE:
            add_bf16(p + "feed_forward.up.weight", (FF_DENSE, H))
            add_bf16(p + "feed_forward.down.weight", (H, FF_DENSE))
            continue
        up = rng.integers(0, 256, size=(N_EXP, FF_EXP, H // 2), dtype=np.uint8)
        up_s = rng.integers(118, 127, size=(N_EXP, FF_EXP, H // 32), dtype=np.uint8)
        dn = rng.integers(0, 256, size=(N_EXP, H, FF_EXP // 2), dtype=np.uint8)
        dn_s = rng.integers(118, 127, size=(N_EXP, H, FF_EXP // 32), dtype=np.uint8)
        t[p + "feed_forward.up_proj"] = ("U8", up)
        t[p + "feed_forward.up_proj_scale"] = ("U8", up_s)
        t[p + "feed_forward.down_proj"] = ("U8", dn)
        t[p + "feed_forward.down_proj_scale"] = ("U8", dn_s)
        ref[p + "up"] = (up, up_s)
        ref[p + "down"] = (dn, dn_s)
        add_bf16(p + "feed_forward.gate_kernel", (H, N_EXP))
        add_f32(p + "feed_forward.router_bias", (N_EXP,))
        add_f32(p + "feed_forward.expert_output_norm.scale", (N_EXP, H))
        add_bf16(p + "feed_forward.shared_up_proj", (H, FF_SHARED))     # stored [in, out], as the real checkpoint
        add_bf16(p + "feed_forward.shared_down_proj", (FF_SHARED, H))
        add_f32(p + "feed_forward.shared_expert_output_norm.scale", (H,))

    write_safetensors(root / "model-00001-of-00001.safetensors", t)
    return cfg, ref, t


def expected_table() -> dict[str, tuple[str, list[int], str, str]]:
    """Every gguf tensor: (type, GGUF ne, source tensor, form). The form is "id" (as stored), "T" (transposed),
    "bf16" (rounded to BF16) or "proj" (as stored, Q8_0 with --core-q8)."""
    want = {
        "token_embd.weight": ("BF16", [H, VOCAB], "tok_embeddings.weight", "bf16"),
        "output.weight": ("BF16", [H, VOCAB], "output.weight", "id"),
        "output_norm.weight": ("F32", [H], "norm.weight", "id"),
    }
    for l in range(N_LAYERS):
        p, b = f"layers.{l}.", f"blk.{l}."
        want[b + "attn_qkv.weight"] = ("BF16", [H, (NH + 2 * NKV) * HD], p + "attention.wqkv.weight", "proj")
        want[b + "attn_output.weight"] = ("BF16", [NH * HD, H], p + "attention.wo.weight", "proj")
        want[b + "attn_q_norm.weight"] = ("F32", [HD], p + "attention.q_norm.weight", "id")
        want[b + "attn_k_norm.weight"] = ("F32", [HD], p + "attention.k_norm.weight", "id")
        want[b + "attn_norm.weight"] = ("F32", [H], p + "attention_norm.weight", "id")
        want[b + "attn_post_norm.weight"] = ("F32", [H], p + "post_attention_norm.weight", "id")
        want[b + "attn_residual_gate.weight"] = ("F32", [H], p + "post_attention_residual.scale", "id")
        want[b + "ffn_norm.weight"] = ("F32", [H], p + "ffn_norm.weight", "id")
        want[b + "ffn_post_norm.weight"] = ("F32", [H], p + "post_ffn_norm.weight", "id")
        want[b + "ffn_residual_gate.weight"] = ("F32", [H], p + "post_ffn_residual.scale", "id")
        if l < N_DENSE:
            want[b + "ffn_up.weight"] = ("BF16", [H, FF_DENSE], p + "feed_forward.up.weight", "proj")
            want[b + "ffn_down.weight"] = ("BF16", [FF_DENSE, H], p + "feed_forward.down.weight", "proj")
        else:
            want[b + "ffn_gate_inp.weight"] = ("BF16", [H, N_EXP], p + "feed_forward.gate_kernel", "T")
            want[b + "exp_probs_b.bias"] = ("F32", [N_EXP], p + "feed_forward.router_bias", "id")
            want[b + "exp_out_norm.weight"] = ("F32", [H, N_EXP], p + "feed_forward.expert_output_norm.scale", "id")
            want[b + "ffn_up_shexp.weight"] = ("BF16", [H, FF_SHARED], p + "feed_forward.shared_up_proj", "Tq")
            want[b + "ffn_down_shexp.weight"] = ("BF16", [FF_SHARED, H], p + "feed_forward.shared_down_proj", "Tq")
            want[b + "ffn_shexp_norm.weight"] = ("F32", [H], p + "feed_forward.shared_expert_output_norm.scale", "id")
    return want


def expected_mxfp4(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """The ggml MXFP4 rows the HF packed nibbles must become, written out from the two layouts: a checkpoint byte holds
    value 2i in its low nibble and 2i+1 in its high nibble; a ggml block is one E8M0 byte and 16 bytes whose byte j
    holds value j (low) and value j + 16 (high)."""
    rows, half = codes.shape
    v = np.empty((rows, half * 2), np.uint8)
    v[:, 0::2] = codes & 0x0F
    v[:, 1::2] = codes >> 4
    v = v.reshape(rows, half * 2 // 32, 32)
    out = np.empty((rows, half * 2 // 32, 17), np.uint8)
    out[..., 0] = scales
    out[..., 1:] = v[:, :, :16] | (v[:, :, 16:] << 4)
    return out.reshape(-1)


def expected_values(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """What the checkpoint's MXFP4 rows dequantize to (E2M1 x 2^(e - 127)), rows x cols."""
    rows, half = codes.shape
    v = np.empty((rows, half * 2), np.uint8)
    v[:, 0::2] = codes & 0x0F
    v[:, 1::2] = codes >> 4
    d = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127)
    return (FP4[v].reshape(rows, half * 2 // 32, 32) * d[..., None]).reshape(rows, half * 2)


def run_convert(root: pathlib.Path, out: pathlib.Path, *extra: str):
    return subprocess.run(
        [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out),
         "--workers", "2", *extra],
        capture_output=True, text=True, check=False,
    )


class TestCheckpointErgo(unittest.TestCase):
    def check_pack(self, out: pathlib.Path, ref: dict, core_q8: bool) -> dict:
        mf = ModelFile(str(out))
        meta = json.loads(mf.read("meta").decode("utf-8"))
        self.assertEqual(meta["arch"], "ergo")
        self.assertEqual(meta["format"], "basalt")
        kv = meta["gguf_kv"]
        self.assertEqual(kv["general.architecture"], "ergo")
        self.assertEqual(kv["ergo.block_count"], N_LAYERS)
        self.assertEqual(kv["ergo.embedding_length"], H)
        self.assertEqual(kv["ergo.vocab_size"], VOCAB)
        self.assertEqual(kv["ergo.attention.head_count"], NH)
        self.assertEqual(kv["ergo.attention.head_count_kv"], NKV)
        self.assertEqual(kv["ergo.attention.key_length"], HD)
        self.assertEqual(kv["ergo.attention.sliding_window"], WIN)
        self.assertEqual(kv["ergo.attention.global_every_n_layers"], GLOBAL_EVERY)
        self.assertAlmostEqual(kv["ergo.attention.layer_norm_rms_epsilon"], EPS, places=18)
        self.assertAlmostEqual(kv["ergo.rope.freq_base"], THETA)
        self.assertEqual(kv["ergo.first_dense_blocks"], N_DENSE)
        self.assertEqual(kv["ergo.feed_forward_length"], FF_DENSE)
        self.assertEqual(kv["ergo.expert_count"], N_EXP)
        self.assertEqual(kv["ergo.expert_used_count"], TOP_K)
        self.assertEqual(kv["ergo.expert_feed_forward_length"], FF_EXP)
        self.assertEqual(kv["ergo.expert_shared_feed_forward_length"], FF_SHARED)
        self.assertAlmostEqual(kv["ergo.expert_routed_scaling_factor"], 8 ** 0.5, places=6)
        self.assertEqual(kv["general.file_type"], 39)
        self.assertNotIn("ergo.attention.global_scale", kv)
        self.assertEqual(meta["checkpoint"]["core_q8"], core_q8)

        # sections: tokenizer/*, experts, experts.layout, gguf, meta
        names = mf.names()
        for want in ("experts", "experts.layout", "gguf", "meta", "tokenizer/vocab.json", "tokenizer/merges.txt",
                     "tokenizer/token_type.json", "tokenizer/tokenizer.json"):
            self.assertIn(want, names)

        # experts.layout: one line per MoE layer, 4096-byte blobs
        up_row, dn_row = H // 32 * 17, FF_EXP // 32 * 17
        raw_blob = FF_EXP * up_row + H * dn_row
        blob = -(-raw_blob // BLOB_ALIGN) * BLOB_ALIGN
        lines = mf.read("experts.layout").decode().splitlines()
        self.assertTrue(lines[0].startswith("# experts v6: layer gu_type d_type offset blob_bytes"))
        self.assertIn(f"n_expert {N_EXP}", lines[0])
        body = [ln for ln in lines if not ln.startswith("#")]
        self.assertEqual(body, [f"{l} 39 39 {(l - N_DENSE) * N_EXP * blob} {blob}" for l in range(N_DENSE, N_LAYERS)])

        # experts: bit-exact MXFP4 repack, zero padding, whole blobs at 4096-byte offsets
        exp = mf.read("experts")
        self.assertEqual(len(exp), (N_LAYERS - N_DENSE) * N_EXP * blob)
        for l in range(N_DENSE, N_LAYERS):
            up_c, up_s = ref[f"layers.{l}.up"]
            dn_c, dn_s = ref[f"layers.{l}.down"]
            for e in range(N_EXP):
                at = ((l - N_DENSE) * N_EXP + e) * blob
                up = expected_mxfp4(up_c[e], up_s[e]).tobytes()
                dn = expected_mxfp4(dn_c[e], dn_s[e]).tobytes()
                self.assertEqual(exp[at:at + len(up)], up, f"layer {l} expert {e} up_proj is not the bit-exact repack")
                self.assertEqual(exp[at + len(up):at + len(up) + len(dn)], dn,
                                 f"layer {l} expert {e} down_proj is not the bit-exact repack")
                self.assertEqual(exp[at + raw_blob:at + blob], bytes(blob - raw_blob), "the blob padding is not zero")
                np.testing.assert_array_equal(G.mxfp4_dequant(np.frombuffer(up, np.uint8), H),
                                              expected_values(up_c[e], up_s[e]))

        # gguf: every tensor's name, type, shape, size, alignment and values
        tens = meta["tensors"]
        want = expected_table()
        self.assertEqual(sorted(tens), sorted(want))
        gguf_off = mf.section("gguf")[0]

        def read(name: str) -> bytes:
            info = tens[name]
            with open(out, "rb") as f:
                f.seek(gguf_off + info["offset"])
                return f.read(info["bytes"])

        for name, (typ, ne, src, form) in want.items():
            info = tens[name]
            is_q8 = core_q8 and form in ("proj", "Tq")   # T: transposed, BF16 always; Tq: transposed, Q8_0 under --core-q8
            self.assertEqual(info["type"], "Q8_0" if is_q8 else typ, name)
            self.assertEqual(info["type_id"], {"F32": 0, "Q8_0": 8, "BF16": 30}[info["type"]], name)
            self.assertEqual(info["shape"], ne, name)
            n = int(np.prod(ne))
            self.assertEqual(info["bytes"], n // 32 * 34 if is_q8 else (4 if typ == "F32" else 2) * n, name)
            self.assertEqual(info["offset"] % 4096, 0, name)
            raw = read(name)
            rows, cols = (ne[1], ne[0]) if len(ne) == 2 else (1, ne[0])
            if is_q8:
                got = dequant_q8_0(raw, cols)
            elif typ == "F32":
                got = np.frombuffer(raw, dtype="<f4")
            else:
                got = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
            got = got.reshape(rows, cols)
            exp = ref[src]
            if form in ("T", "Tq"):
                exp = exp.T
            elif form == "bf16":
                exp = S._bf16_to_f32(f32_to_bf16_rne(exp))
            exp = exp.reshape(rows, cols)
            if is_q8:
                rel = np.linalg.norm(got - exp) / np.linalg.norm(exp)
                self.assertLess(rel, 1e-2, f"{name}: Q8_0 is {rel:.4f} away from its BF16 source")
            else:
                np.testing.assert_array_equal(got, exp, err_msg=name)

        # tokenizer: the SentencePiece-style tables and the pack's pre-tokenizer rule
        tk = json.loads(mf.read("tokenizer/tokenizer.json").decode("utf-8"))
        self.assertEqual(tk["pre"], "ergo")
        self.assertEqual(tk["pre_patterns"], [r"(?s).+"])
        self.assertEqual(tk["vocab_size"], VOCAB)
        types = json.loads(mf.read("tokenizer/token_type.json").decode("utf-8"))
        self.assertEqual(types.count(6), 256)
        self.assertEqual(kv["tokenizer.ggml.pre"], "ergo")
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 260)
        self.assertEqual(kv["tokenizer.ggml.bos_token_id"], 258)
        return meta

    @needs_regex
    def test_end_to_end_convert_and_verify(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-ergo.basalt"
            _, ref, _ = make_mini_checkpoint(root, rng)
            proc = run_convert(root, out)
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.check_pack(out, ref, core_q8=False)

    @needs_regex
    def test_core_q8(self):
        rng = np.random.default_rng(43)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-ergo-q8.basalt"
            _, ref, _ = make_mini_checkpoint(root, rng)
            proc = run_convert(root, out, "--core-q8")
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            meta = self.check_pack(out, ref, core_q8=True)
            for name, info in meta["tensors"].items():
                if info["type"] == "Q8_0":
                    self.assertTrue(name.endswith(("attn_qkv.weight", "attn_output.weight", "ffn_up.weight",
                                                   "ffn_down.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")),
                                    f"{name} is Q8_0, which --core-q8 does not quantize")

    @needs_regex
    def test_warm_format_flag_records_the_key(self):
        """--warm-format NAME records moe.warm_format NAME in the pack; with no flag the key is absent (no warm tier)."""
        rng = np.random.default_rng(44)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "ckpt"
            _, ref, _ = make_mini_checkpoint(root, rng)
            out = pathlib.Path(td) / "mini-ergo-warm.basalt"
            proc = run_convert(root, out, "--warm-format", "q3a-g32-fp8")
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            meta = self.check_pack(out, ref, core_q8=False)
            self.assertEqual(meta["gguf_kv"].get("moe.warm_format"), "q3a-g32-fp8")
            self.assertIn("runs without a warm tier until a warm copy is written", proc.stdout)
            plain = pathlib.Path(td) / "mini-ergo-plain.basalt"
            proc = run_convert(root, plain)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("warm_format", proc.stdout)
            self.assertNotIn("moe.warm_format", json.loads(ModelFile(str(plain)).read("meta").decode("utf-8"))["gguf_kv"])
            bad = run_convert(root, pathlib.Path(td) / "bad.basalt", "--warm-format", "q2")
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("q2a-g32-fp8", bad.stderr)
            nowarm = pathlib.Path(td) / "mini-ergo-none.basalt"
            proc = run_convert(root, nowarm, "--warm-format", "none")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            nowarm_kv = json.loads(ModelFile(str(nowarm)).read("meta").decode("utf-8"))["gguf_kv"]
            self.assertEqual(nowarm_kv.get("moe.warm_format"), "none")
            plan = run_convert(root, pathlib.Path(td) / "plan.basalt", "--dry-run", "--warm-format", "q2a-g32-fp8")
            self.assertEqual(plan.returncode, 0, plan.stderr)
            self.assertFalse((pathlib.Path(td) / "plan.basalt").exists())
            self.assertIn("would record moe.warm_format=q2a-g32-fp8", plan.stdout)
            refused = run_convert(root, pathlib.Path(td) / "refused.basalt", "--warm-format", "q2a-g32-fp8",
                                  "--max-part-gb", "0.000001")
            self.assertNotEqual(refused.returncode, 0)
            self.assertNotIn("recorded moe.warm_format", refused.stdout)
            self.assertFalse([l for l in plan.stdout.splitlines() if l.startswith("recorded ")])   # a dry run records nothing

    def test_core_q8_only_with_ergo(self):
        """--core-q8 on any other checkpoint is a usage error; on ergo, or unset, it passes."""
        import argparse
        import checkpoint_ergo as EG

        class Ap:
            def error(self, msg):
                raise SystemExit(msg)
        EG.check_core_q8(argparse.Namespace(core_q8=True), Ap(), "ergo")
        EG.check_core_q8(argparse.Namespace(core_q8=False), Ap(), "qwen3_5_moe")
        wants_q8, ap = argparse.Namespace(core_q8=True), Ap()
        with self.assertRaisesRegex(SystemExit, "--core-q8 goes with an ergo checkpoint"):
            EG.check_core_q8(wants_q8, ap, "qwen3_5_moe")

    def test_cache_block_key(self):
        """The pack states its cache block size under the model-neutral key, and only when its rows tile a block."""
        import checkpoint_ergo as EG

        class G:
            def __init__(self, hidden: int, ff: int):
                self.hidden, self.ff = hidden, ff

        # The mini geometry's rows do not tile a 69632-byte block: no key, so the pack is served by whole experts.
        self.assertEqual(EG.cache_block_bytes(G(H, FF_EXP)), 0)
        # The real geometry's 16 up rows and 32 down rows are exactly one block each: the key says so.
        self.assertEqual(EG.cache_block_bytes(G(8192, 4096)), EG.CACHE_BLOCK_BYTES)
        self.assertEqual(EG.CACHE_BLOCK_BYTES, 69632)
        # A hidden size that is not whole 32-value MXFP4 groups has no block size, even when the truncated row tiles.
        self.assertEqual(EG.cache_block_bytes(G(8200, 4096)), 0)
        self.assertEqual(EG.cache_block_bytes(G(8192, 4100)), 0)
        # The key model_kv adds: the model-neutral name with the block size, or nothing (and a notice) when none.
        self.assertEqual(EG.cache_block_kv(G(8192, 4096)), {"moe.cache_block_bytes": 69632})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(EG.cache_block_kv(G(H, FF_EXP)), {})
        self.assertIn("served by whole experts only", err.getvalue())

    def test_cache_block_kv_in_model_kv(self):
        """model_kv on the mini checkpoint states no block size, and says so."""
        import checkpoint_ergo as EG
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "ckpt"
            make_mini_checkpoint(root, np.random.default_rng(7))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                kv = EG.model_kv(EG.ErgoCheckpoint(root), "test")
        self.assertNotIn("moe.cache_block_bytes", kv)
        self.assertIn("no moe.cache_block_bytes written", err.getvalue())

    def test_cache_block_bytes_matches_cpp(self):
        """The converter's block size is the C++ loader's: a pack the converter writes is one the loader opens."""
        import checkpoint_ergo as EG
        hpp = (pathlib.Path(__file__).resolve().parents[2] / "src/models/ergo/expert_cache.hpp").read_text(encoding="utf-8")
        unit = re.search(r"kCacheBlockUnitBytes = (\d+);", hpp)
        self.assertIsNotNone(unit)
        self.assertIn("kCacheBlockBytes = kCacheBlockUnitBytes;", hpp)
        self.assertEqual(int(unit.group(1)), EG.CACHE_BLOCK_BYTES)

    def test_rejects_unexpected_config(self):
        """A config the converter does not implement is refused with a message that says which key."""
        cases = [
            (lambda c: c.update(model_type="ernie5_5_moe"), "model_type"),
            (lambda c: c["quantization_config"].update(quant_method="mxfp8"), "mxfp4"),
            (lambda c: c.update(moe_intermediate_size=48), "multiples of 32"),
            (lambda c: c.update(hidden_size=48), "multiples of 32"),
            (lambda c: c.update(head_dim=32), "head_dim"),
            (lambda c: c.update(tie_word_embeddings=True), "tie_word_embeddings"),
            (lambda c: c.pop("local_attention_window"), "local_attention_window"),
            (lambda c: c.update(moe_routing_method="softmax_topk"), "moe_routing_method"),
            (lambda c: c.update(num_experts_per_tok=9), "num_experts_per_tok"),
            (lambda c: c.pop("num_experts"), "num_experts"),
            (lambda c: c.update(global_attention_scale=0.25), "global_attention_scale"),
        ]
        for mutate, text in cases:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td) / "ckpt"
                cfg, _, _ = make_mini_checkpoint(root, np.random.default_rng(7))
                mutate(cfg)
                (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
                try:
                    ck = G.ErgoCheckpoint(root)
                    G.Experts(ck)
                    G.Plan(ck)
                    G.model_kv(ck, "test")
                except S.ConvertError as e:
                    self.assertIn(text, str(e), f"the {text!r} case was refused for another reason")
                    continue
                self.fail(f"a config that changes {text!r} was converted")

    def test_rejects_unexpected_tensors(self):
        """A tensor that is missing, unknown, of another dtype or of another shape is refused."""
        def drop(t):
            del t["layers.1.attention.wo.weight"]

        def unknown(t):
            t["layers.1.feed_forward.bogus"] = ("F32", np.zeros(3, "<f4"))

        def dtype(t):
            t["layers.1.attention_norm.weight"] = ("BF16", np.zeros(H, "<u2"))

        def shape(t):
            t["layers.1.feed_forward.router_bias"] = ("F32", np.zeros(N_EXP + 1, "<f4"))

        def expert_shape(t):
            t["layers.1.feed_forward.up_proj_scale"] = ("U8", np.zeros((N_EXP, FF_EXP, H // 32 + 1), np.uint8))

        for case, text in (("drop", "attention.wo.weight"), ("unknown", "no pack counterpart"),
                           ("dtype", "expected F32"), ("shape", "expected F32 [4]"),
                           ("expert_shape", "up_proj_scale")):
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td) / "ckpt"
                _, _, t = make_mini_checkpoint(root, np.random.default_rng(7))
                {"drop": drop, "unknown": unknown, "dtype": dtype, "shape": shape,
                 "expert_shape": expert_shape}[case](t)
                write_safetensors(root / "model-00001-of-00001.safetensors", t)
                try:
                    ck = G.ErgoCheckpoint(root)
                    G.Experts(ck)
                    G.Plan(ck)
                except S.ConvertError as e:
                    self.assertIn(text, str(e), f"the {case!r} case was refused for another reason")
                    continue
                self.fail(f"the {case!r} tensors were converted")

    @needs_regex
    def test_nan_scale_byte_leaves_no_pack(self):
        rng = np.random.default_rng(44)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-ergo.basalt"
            _, _, t = make_mini_checkpoint(root, rng)
            scales = t["layers.2.feed_forward.down_proj_scale"][1].copy()
            scales[1, 0] = 255                       # UE8M0 NaN
            t["layers.2.feed_forward.down_proj_scale"] = ("U8", scales)
            write_safetensors(root / "model-00001-of-00001.safetensors", t)
            proc = run_convert(root, out)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("255", proc.stderr)
            self.assertFalse(out.exists())
            self.assertEqual([p.name for p in pathlib.Path(td).iterdir() if p.name.startswith(".")], [])


    @needs_regex
    def test_section_over_part_limit_is_refused_before_writing(self):
        """A section larger than one part (Ergo's 575 GB experts against the 480 GB default) is refused in the size
        pass, before any section is written, naming the section and the --max-part-gb that would hold it."""
        rng = np.random.default_rng(45)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-ergo.basalt"
            make_mini_checkpoint(root, rng)
            proc = run_convert(root, out, "--max-part-gb", "0.001")   # 1 MB: less than a part's header alone
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("section experts", proc.stderr)
            self.assertIn("--max-part-gb", proc.stderr)
            self.assertIn("before writing", proc.stderr)
            self.assertNotIn("writing sections", proc.stdout)
            self.assertFalse(out.exists())
            self.assertEqual([p.name for p in pathlib.Path(td).iterdir() if p.name.startswith(".")], [])

    @needs_regex
    def test_dry_run_plans_every_large_section_without_writing(self):
        """--dry-run on an ergo checkpoint prints the size of the experts and gguf sections, equal to what the real
        conversion writes, says whether they fit, and writes nothing (an existing output is left as it was)."""
        rng = np.random.default_rng(46)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-ergo.basalt"
            make_mini_checkpoint(root, rng)
            out.write_bytes(b"keep")   # the size pass runs even over an existing output, and leaves it alone
            proc = run_convert(root, out, "--dry-run", "--max-part-gb", "300")
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            up_row, dn_row = H // 32 * 17, FF_EXP // 32 * 17
            blob = -(-(FF_EXP * up_row + H * dn_row) // BLOB_ALIGN) * BLOB_ALIGN
            experts = (N_LAYERS - N_DENSE) * N_EXP * blob
            self.assertRegex(proc.stdout, rf"size plan: experts\s+{experts} bytes")
            self.assertRegex(proc.stdout, r"size plan: gguf\s+\d+ bytes")
            self.assertIn("the large sections (experts, gguf) fit --max-part-gb 300", proc.stdout)
            self.assertNotIn("every section", proc.stdout)
            self.assertNotIn("writing sections", proc.stdout)
            self.assertEqual(out.read_bytes(), b"keep")
            real = pathlib.Path(td) / "real.basalt"
            done = run_convert(root, real)
            self.assertEqual(done.returncode, 0, done.stderr)
            mf = ModelFile(str(real))
            for name in ("experts", "gguf"):   # the plan is the bytes the writer lays down, not an estimate
                self.assertRegex(proc.stdout, rf"size plan: {name}\s+{mf.section(name)[1]} bytes")


class SizePass(unittest.TestCase):
    """The size pass: check_part_limit at its boundary in whole bytes (no --max-part-gb float round trip), the gguf
    drift guard, and the flags around it."""

    def test_gguf_write_that_drifts_from_the_plan_is_refused(self):
        tensor = types.SimpleNamespace(expected_bytes=lambda: 10, type_name="F32", type_id=0, ne=[10])
        plan = types.SimpleNamespace(tensors={"t": tensor}, chunks=lambda n, pool: iter([b"x" * 10]))

        class Writer:
            def __init__(self, offs, size):
                self.offs, self.entries = offs, [("gguf", 0, size)]

            def add_parts(self, name, parts, align):
                return self.offs

        for offs, size, why in (([0], 11, "11 bytes written, 10 planned"), ([4096], 10, "offsets [4096], planned [0]")):
            job = types.SimpleNamespace(w=Writer(offs, size), _report=lambda *a: None)
            with self.assertRaises(S.ConvertError) as e:
                G._write_gguf(job, plan, None)
            self.assertIn(why, str(e.exception))

    def test_exact_fit_passes_and_one_byte_less_is_refused(self):
        size = 1_234_567_891   # the part it needs is just over 1.236 GB: the suggestion rounds up to 2
        need = M.part_bytes_for(size)
        for name in ("experts", "gguf"):
            sizes = [(n, size if n == name else 1) for n in ("experts", "gguf")]
            self.assertIsNone(G.check_part_limit(sizes, need), name)
            msg = G.check_part_limit(sizes, need - 1)
            self.assertIn(f"section {name}: {size} bytes", msg)
            self.assertIn("--max-part-gb to at least 2 ", msg)

    def test_existing_output_is_refused_before_the_checkpoint_is_read(self):
        """Without --force a real run refuses an existing output first, before the (slow) checkpoint scan."""
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "x.basalt"
            root.mkdir()
            (root / "config.json").write_text(json.dumps({"model_type": "ergo"}))   # no weights: unreadable
            out.write_bytes(b"keep")
            proc = run_convert(root, out)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("exists (use --force", proc.stderr)
            self.assertEqual(out.read_bytes(), b"keep")

    def test_dry_run_is_not_refused_for_another_checkpoint_type(self):
        """--dry-run with a --checkpoint is the size pass of every family now, not the ergo's alone: another model
        type is not refused for it."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "ckpt"
            root.mkdir()
            (root / "config.json").write_text(json.dumps({"model_type": "qwen3_moe"}))
            proc = run_convert(root, pathlib.Path(td) / "x.basalt", "--dry-run")
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("--dry-run", proc.stderr)


class AddedNewlineTokenizer(unittest.TestCase):
    """Ergo's real tokenizer lists '\n' and '\n\n' as added, non-special tokens that sit in the BPE vocabulary at
    their own ids and that merges use ('\n' + '\n' -> '\n\n'). They must be spelled and merged like any vocabulary
    token; an added token no merge uses keeps its user-defined text, a special one stays a control token."""

    def test_added_tokens_in_merges(self):
        import types
        import checkpoint as C
        import checkpoint_gemma4 as G4
        nl = chr(10)
        vocab = {f"<0x{b:02X}>": b for b in range(256)}
        vocab.update({nl: 256, nl + nl: 257, "a": 258, "aa": 259, "<x>": 260, "<eos>": 261})
        added = [{"id": 256, "content": nl, "special": False, "normalized": True},
                 {"id": 257, "content": nl + nl, "special": False, "normalized": True},
                 {"id": 260, "content": "<x>", "special": False},
                 {"id": 261, "content": "<eos>", "special": True}]
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "tokenizer.json").write_text(json.dumps({
                "added_tokens": added,
                "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
                "model": {"type": "BPE", "byte_fallback": True, "vocab": vocab,
                          "merges": [[nl, nl], ["a", "a"]]}}), encoding="utf-8")
            (root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}), encoding="utf-8")
            kv = G4.tokenizer_kv(types.SimpleNamespace(dir=root, text={"vocab_size": 262}))
        tokens, ttype, merges = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.token_type"], kv["tokenizer.ggml.merges"]
        lf = chr(0x10A)   # byte 0x0A in GPT-2's byte alphabet
        self.assertEqual(tokens[256], lf)
        self.assertEqual(tokens[257], lf + lf)
        self.assertEqual(ttype[256], C.NORMAL)
        self.assertEqual(ttype[257], C.NORMAL)
        self.assertIn(lf + " " + lf, merges)
        self.assertEqual((tokens[260], ttype[260]), ("<x>", C.USER_DEFINED))
        self.assertEqual((tokens[261], ttype[261]), ("<eos>", C.CONTROL))


class TestFormAndNe(unittest.TestCase):
    """_form_and_ne alone: orientation.py decides what transposes, and Q8_0 is checked on the axis it quantizes."""

    @staticmethod
    def plan(core_q8):
        plan = object.__new__(G.Plan)
        plan.core_q8 = core_q8
        return plan

    def test_q8_of_an_in_out_tensor_checks_the_axis_it_quantizes(self):
        # stored [in, out]; transposed to [out, in], so Q8_0 blocks run along in (shape[0]), never out
        down = "layers.3.feed_forward.shared_down_proj"
        q8, plain = self.plan(True), self.plan(False)
        with self.assertRaisesRegex(S.ConvertError, "48 columns"):
            q8._form_and_ne(down, "proj", [48, 64])
        self.assertEqual(q8._form_and_ne(down, "proj", [64, 48]), ("q8_t", [64, 48]))
        self.assertEqual(plain._form_and_ne(down, "proj", [48, 64]), ("bf16_t", [48, 64]))
        router = "layers.3.feed_forward.gate_kernel"   # BF16 even under --core-q8
        self.assertEqual(q8._form_and_ne(router, "bf16_t", [64, 4]), ("bf16_t", [64, 4]))

    def test_orientation_py_is_the_one_authority(self):
        plain = self.plan(False)
        with self.assertRaisesRegex(S.ConvertError, "cannot transpose"):
            plain._form_and_ne("layers.3.feed_forward.shared_up_proj", "f32", [64, 64])
        with self.assertRaisesRegex(S.ConvertError, "does not list"):
            plain._form_and_ne("layers.3.feed_forward.up_proj", "bf16_t", [64, 64])
        with self.assertRaisesRegex(S.ConvertError, "cannot transpose"):   # a listed tensor is declared proj or bf16_t
            plain._form_and_ne("layers.3.feed_forward.shared_up_proj", "bf16", [64, 96])
        with self.assertRaisesRegex(S.ConvertError, "not one a table may declare"):
            plain._form_and_ne("layers.3.feed_forward.shared_up_proj", "q8_t", [64, 64])


if __name__ == "__main__":
    unittest.main()
