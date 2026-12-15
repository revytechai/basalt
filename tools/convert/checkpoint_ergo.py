"""An ergo pack (Amazon's Ergo: sliding-window and global attention layers, a dense first block, then sigmoid top-k MoE
layers with a shared expert and MXFP4 routed experts) straight from the Hugging Face safetensors checkpoint
(`Amazon-FMR/Ergo`), for tools/convert/convert.py.

  experts             the routed experts of MoE layers (l >= num_dense_blocks), one blob per expert of
                      [up (moe_intermediate rows of hidden values) | down (hidden rows of moe_intermediate values)]
                      packed bit-exact as ggml MXFP4 (type 39: 17-byte blocks of 1 UE8M0 scale + 16 split-half nibble
                      bytes per 32 values) from the checkpoint's U8 paired nibbles and U8 E8M0 scales. A blob is
                      zero-padded to a multiple of 4096 bytes, so every expert starts on a 4096-byte boundary of the
                      section and the engine reads a whole expert with one pread: 35 651 584 bytes (34 MiB, already a
                      multiple of 4096) for the released geometry (hidden 8192, moe_intermediate 4096)
  experts.layout      one `layer 39 39 offset blob_bytes` line per MoE layer (blob_bytes is the padded size)
  gguf                every other language-model tensor under Basalt's ergo names:
                        - attention (the fused wqkv: q rows, then k, then v), shared-expert and dense-layer projections
                          BF16 (--core-q8: Q8_0, ggml reference rounding)
                        - the router gate_kernel and the shared expert's up and down projections are stored [in, out]
                          and transposed to [out, in] (orientation.py, as transformers loads them)
                        - norms, residual gates, router bias and the per-expert / shared output norms F32
                        - token_embd.weight and output.weight BF16 (tok_embeddings is F32 in the checkpoint)
  tokenizer/*, meta   from config.json, generation_config.json, tokenizer.json, tokenizer_config.json and README.md

What the reference implementation settles (transformers' models/ergo and integrations/mxfp4.py):
  * MXFP4 nibble order: `_convert_moe_packed_tensors` reads value 2i from the low nibble of a checkpoint byte and value
    2i+1 from its high nibble, with the scale byte e meaning 2^(e - 127). ggml's block holds value j in the low nibble
    of its byte j and value j + 16 in the high nibble (include/basalt/ggml/ggml_common.h), so the rows are repacked,
    not copied.
  * Orientation: the checkpoint's `up_proj` is [experts, moe_intermediate, hidden] and `down_proj`
    [experts, hidden, moe_intermediate], the transposes of transformers' ErgoExperts.up_proj
    [experts, hidden, moe_intermediate] and down_proj [experts, moe_intermediate, hidden], which the model multiplies
    as `x @ W`. The pack keeps the checkpoint's rows; the engine multiplies by their transpose.
  * Layer kinds: layer i is global (full attention, no rotary embedding) when (i + 1) % global_attention_every_n_layers
    == 0, and sliding (the last `local_attention_window` tokens, rotary) otherwise. A non-null
    global_attention_scale is refused: nothing here applies it.
Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_file as CF
import checkpoint_gemma4 as G4          # its SentencePiece-style tokenizer reader, which Ergo's tokenizer needs
import checkpoint_qwen35 as Q
import model_sections as S
import orientation as O
import pack_build as P
import warm_format as WF               # --warm-format: the moe.warm_format key
from checkpoint_ernie55 import _pread_bytes, mxfp4_dequant  # noqa: F401
from checkpoint_experts import mxfp4_rows  # noqa: E402
from size_pass import check_part_limit, print_size_plan  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream, parts_layout  # noqa: E402

ARCH = "ergo"
MXFP4 = 39
TYPE_ID = {"F32": 0, "Q8_0": 8, "BF16": 30, "MXFP4": 39}
BLOB_ALIGN = 4096
EXPERTS_PER_JOB = 8
ROWS_PER_JOB = 1 << 22
# The expert cache block: 16 up rows or 32 down rows of MXFP4, one contiguous 4 KiB-aligned read of an expert blob
# (the same constant as src/models/ergo/expert_cache.hpp's kCacheBlockBytes, held equal by a test; provisional until the O_DIRECT reads pick
# the multiple).  A geometry whose rows do not tile a block has no block size: its pack is served by whole experts.
CACHE_BLOCK_UP_ROWS = 16
CACHE_BLOCK_DOWN_ROWS = 32
CACHE_BLOCK_BYTES = 17 * BLOB_ALIGN
CACHE_BLOCK_KEY = "moe.cache_block_bytes"   # the model-neutral pack key (the loader still reads ergo.cache_block_bytes)

# Checkpoint tensor (without `layers.N.`) -> (GGUF name after `blk.N.`, form). Forms:
#   "proj"     BF16 projection as stored (Q8_0 with --core-q8)
#   "bf16"     BF16 as stored
#   "bf16_t"   BF16 [in, out] transposed to [out, in]
#   "f32"      F32 as stored
#   "q8_t"     (picked, never declared) BF16 [in, out] transposed, then Q8_0 under --core-q8
FFN_NORM = "ffn_norm.weight"
OUTPUT_W = "output.weight"
LAYER = {
    "attention.wqkv.weight": ("attn_qkv.weight", "proj"),
    "attention.wo.weight": ("attn_output.weight", "proj"),
    "attention.q_norm.weight": ("attn_q_norm.weight", "f32"),
    "attention.k_norm.weight": ("attn_k_norm.weight", "f32"),
    "attention_norm.weight": ("attn_norm.weight", "f32"),
    "post_attention_norm.weight": ("attn_post_norm.weight", "f32"),
    "post_attention_residual.scale": ("attn_residual_gate.weight", "f32"),
    FFN_NORM: (FFN_NORM, "f32"),
    "post_ffn_norm.weight": ("ffn_post_norm.weight", "f32"),
    "post_ffn_residual.scale": ("ffn_residual_gate.weight", "f32"),
}
LAYER_DENSE = {
    "feed_forward.up.weight": ("ffn_up.weight", "proj"),
    "feed_forward.down.weight": ("ffn_down.weight", "proj"),
}
LAYER_MOE = {
    "feed_forward.gate_kernel": ("ffn_gate_inp.weight", "bf16_t"),
    "feed_forward.router_bias": ("exp_probs_b.bias", "f32"),
    "feed_forward.expert_output_norm.scale": ("exp_out_norm.weight", "f32"),
    "feed_forward.shared_up_proj": ("ffn_up_shexp.weight", "proj"),
    "feed_forward.shared_down_proj": ("ffn_down_shexp.weight", "proj"),
    "feed_forward.shared_expert_output_norm.scale": ("ffn_shexp_norm.weight", "f32"),
}
GLOBAL = {
    "tok_embeddings.weight": ("token_embd.weight", "f32_bf16"),
    OUTPUT_W: (OUTPUT_W, "bf16"),
    "norm.weight": ("output_norm.weight", "f32"),
}
EXPERT_KEYS = frozenset({"feed_forward.up_proj", "feed_forward.up_proj_scale",
                         "feed_forward.down_proj", "feed_forward.down_proj_scale"})
METHODS = {
    "bf16": "BF16 as stored",
    "bf16_t": "BF16 transposed [in, out] -> [out, in] (the tensors orientation.py lists: the router, the shared expert)",
    "f32": "F32 as stored",
    "f32_bf16": "F32 rounded to the nearest BF16, ties to even (the token embedding)",
    "q8": "BF16 values quantized once to Q8_0 (ggml reference rounding)",
    "q8_t": "BF16 [in, out] transposed to [out, in], then quantized to Q8_0 (--core-q8 on an orientation.py tensor)",
}


def _req(d: dict, key: str, where: str = "config.json"):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        raise S.ConvertError(f"{where}: missing required key {key!r}")
    return d[key]


class Geometry:
    """The config.json numbers every part of the converter agrees on; anything else is refused here."""

    def __init__(self, c: dict):
        self.n_layers = int(_req(c, "num_hidden_layers"))
        self.hidden = int(_req(c, "hidden_size"))
        self.n_heads = int(_req(c, "num_attention_heads"))
        self.n_kv = int(_req(c, "num_key_value_heads"))
        self.head_dim = int(_req(c, "head_dim"))
        self.vocab = int(_req(c, "vocab_size"))
        self.dense_ff = int(_req(c, "first_dense_intermediate_size"))
        self.n_dense = int(_req(c, "num_dense_blocks"))
        self.ff = int(_req(c, "moe_intermediate_size"))
        self.shared_ff = int(_req(c, "shared_intermediate_size"))
        self.n_expert = int(_req(c, "num_experts"))
        self.top_k = int(_req(c, "num_experts_per_tok"))
        self.ctx = int(_req(c, "max_position_embeddings"))
        self.eps = float(_req(c, "rms_norm_eps"))
        self.theta = float(_req(c, "rope_theta"))
        self.scaling = float(_req(c, "moe_routed_scaling_factor"))
        self.global_every = int(_req(c, "global_attention_every_n_layers"))
        if "local_attention_window" in c and "sliding_window" in c \
                and c["local_attention_window"] != c["sliding_window"]:
            raise S.ConvertError("config.json: local_attention_window and sliding_window differ")
        window = c.get("local_attention_window", c.get("sliding_window"))
        if window is None:
            raise S.ConvertError("config.json: missing required key 'local_attention_window' (or 'sliding_window')")
        self.window = int(window)
        if self.hidden % 32 or self.ff % 32:
            raise S.ConvertError(f"MXFP4 experts require multiples of 32, got hidden={self.hidden} "
                                 f"moe_intermediate={self.ff}")
        if self.head_dim * self.n_heads != self.hidden:
            raise S.ConvertError(f"config.json: head_dim {self.head_dim} x {self.n_heads} heads is not hidden_size "
                                 f"{self.hidden}")
        if self.n_heads % self.n_kv:
            raise S.ConvertError(f"config.json: {self.n_heads} heads are not a multiple of {self.n_kv} key-value heads")
        if self.top_k > self.n_expert:
            raise S.ConvertError(f"config.json: num_experts_per_tok {self.top_k} is more than the {self.n_expert} experts")
        if not 0 <= self.n_dense <= self.n_layers:
            raise S.ConvertError(f"config.json: num_dense_blocks {self.n_dense} is not within the {self.n_layers} layers")
        if c.get("global_attention_scale") is not None:
            raise S.ConvertError(f"config.json: global_attention_scale {c['global_attention_scale']!r}; the pack and the "
                                 "reference forward are for a checkpoint without it")
        if c.get("tie_word_embeddings"):
            raise S.ConvertError("config.json: tie_word_embeddings; the checkpoint's output.weight is a separate tensor")
        if c.get("moe_routing_method", "sigmoid_topk") != "sigmoid_topk":
            raise S.ConvertError(f"config.json: moe_routing_method {c['moe_routing_method']!r}, expected 'sigmoid_topk'")
        if c.get("moe_load_balance_strategy", "deepseek") != "deepseek":
            raise S.ConvertError(f"config.json: moe_load_balance_strategy {c['moe_load_balance_strategy']!r}, expected "
                                 "'deepseek'")
        if not c.get("moe_expert_output_rms_norm", True):
            raise S.ConvertError("config.json: moe_expert_output_rms_norm is false; the pack holds the per-expert norms")
        qc = _req(c, "quantization_config")
        method = _req(qc, "quant_method", "config.json.quantization_config")
        if method != "mxfp4":
            raise S.ConvertError(f"config.json.quantization_config: quant_method {method!r}, expected 'mxfp4'")

    def is_global(self, layer: int) -> bool:
        """Layer i attends to the whole context (and takes no rotary embedding) when (i + 1) % n == 0."""
        return (layer + 1) % self.global_every == 0


class ErgoCheckpoint(CF.Checkpoint):
    """The safetensors shards of an Ergo checkpoint (model-NNNNN-of-NNNNN.safetensors), read with pread."""

    def __init__(self, d):
        super().__init__(d)
        if self.config.get("model_type") != "ergo":
            raise S.ConvertError(f"config.json: model_type {self.config.get('model_type')!r}, expected 'ergo'")

    def raw(self, name: str) -> np.ndarray:
        p, off, _, _, n = self.t[name]
        return np.frombuffer(_pread_bytes(str(p), off, n), dtype=np.uint8)


class Experts:
    """The `experts` section: per MoE layer, n_expert blobs of [up | down] in GGML MXFP4 (type 39), each zero-padded
    to a multiple of BLOB_ALIGN bytes."""

    def __init__(self, ck: ErgoCheckpoint):
        self.ck = ck
        self.g = g = Geometry(ck.config)
        self.up_row = g.hidden // 32 * 17
        self.dn_row = g.ff // 32 * 17
        self.raw_bytes = g.ff * self.up_row + g.hidden * self.dn_row
        self.blob_bytes = -(-self.raw_bytes // BLOB_ALIGN) * BLOB_ALIGN
        self.pad = self.blob_bytes - self.raw_bytes
        self.layers: list[tuple[int, int, int]] = []
        offset = 0
        for l in range(g.n_dense, g.n_layers):
            p = f"layers.{l}.feed_forward."
            ck.need(p + "up_proj", "U8", [g.n_expert, g.ff, g.hidden // 2])
            ck.need(p + "up_proj_scale", "U8", [g.n_expert, g.ff, g.hidden // 32])
            ck.need(p + "down_proj", "U8", [g.n_expert, g.hidden, g.ff // 2])
            ck.need(p + "down_proj_scale", "U8", [g.n_expert, g.hidden, g.ff // 32])
            self.layers.append((l, offset, self.blob_bytes))
            offset += self.blob_bytes * g.n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes "
                f"(n_expert {self.g.n_expert}, total {self.total})\n")
        return (head + "".join(f"{l} {MXFP4} {MXFP4} {off} {blob}\n" for l, off, blob in self.layers)).encode()

    def jobs(self):
        """One job per run of experts of a layer: (path, offset, bytes) of each matrix's codes and scales."""
        ck, g = self.ck, self.g
        for l, _, _ in self.layers:
            p = f"layers.{l}.feed_forward."
            for e0 in range(0, g.n_expert, EXPERTS_PER_JOB):
                batch = []
                for e in range(e0, min(g.n_expert, e0 + EXPERTS_PER_JOB)):
                    spec = []
                    for name, rows, cols in (("up_proj", g.ff, g.hidden), ("down_proj", g.hidden, g.ff)):
                        wp, woff, _, _, wn = ck.t[p + name]
                        sp, soff, _, _, sn = ck.t[p + name + "_scale"]
                        spec.append((str(wp), woff + e * (wn // g.n_expert), wn // g.n_expert,
                                     str(sp), soff + e * (sn // g.n_expert), sn // g.n_expert, rows, cols))
                    batch.append((l, e, spec))
                yield ("experts", batch, self.pad)

    def chunks(self, pool, depth: int = 8):
        for b in S.bounded_imap(pool, _job, self.jobs(), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


class Tensor:
    def __init__(self, name: str, form: str, src: str, ne: list[int], src_dtype: str):
        self.name, self.form, self.src, self.ne, self.src_dtype = name, form, src, ne, src_dtype
        self.type_name = {"f32": "F32", "bf16": "BF16", "bf16_t": "BF16", "f32_bf16": "BF16", "q8": "Q8_0",
                          "q8_t": "Q8_0"}[form]
        self.type_id = TYPE_ID[self.type_name]

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "BF16": 2 * n, "Q8_0": n // 32 * 34}[self.type_name]


def _key_of(src: str) -> str:
    """A checkpoint tensor's name without its layers.N. prefix: the key orientation.py and the shape table use."""
    return src.split(".", 2)[2] if src.startswith("layers.") else src


def _need_q8_cols(src: str, cols: int):
    if cols % 32:
        raise S.ConvertError(f"{src}: {cols} columns are not a multiple of 32 for Q8_0")


class Plan:
    """All non-expert `gguf` tensors of an ergo pack."""

    def __init__(self, ck: ErgoCheckpoint, core_q8: bool = False):
        self.ck = ck
        self.g = g = Geometry(ck.config)
        self.core_q8 = core_q8
        self.tensors: dict[str, Tensor] = {}
        unknown = [k for k in ck.order if not self._place(k)]
        if unknown:
            raise S.ConvertError("checkpoint tensors with no pack counterpart: " + ", ".join(unknown[:8]))
        self._check_complete()

    def _place(self, k: str) -> bool:
        """Adds checkpoint tensor k to the plan; False when it has no pack counterpart."""
        m = re.fullmatch(r"layers\.(\d+)\.(.+)", k)
        if m is None:
            if k not in GLOBAL:
                return False
            self._add(GLOBAL[k][0], GLOBAL[k][1], k)
            return True
        l, sub = int(m.group(1)), m.group(2)
        if l >= self.g.n_layers:
            return False
        if sub in EXPERT_KEYS:
            return l >= self.g.n_dense          # experts go to the expert pack; a dense layer has none
        rule = LAYER.get(sub) or (LAYER_DENSE if l < self.g.n_dense else LAYER_MOE).get(sub)
        if rule is None:
            return False
        self._add(f"blk.{l}.{rule[0]}", rule[1], k)
        return True

    def _shape_of(self, key: str) -> list[int]:
        """The shape the checkpoint's tensor must have, from the config."""
        g = self.g
        h = g.hidden
        if key in ("tok_embeddings.weight", OUTPUT_W):
            return [g.vocab, h]
        if key == "norm.weight":
            return [h]
        sub = _key_of(key)
        shapes = {
            "attention.wqkv.weight": ((g.n_heads + 2 * g.n_kv) * g.head_dim, h),
            "attention.wo.weight": (h, g.n_heads * g.head_dim),
            "attention.q_norm.weight": (g.head_dim,),
            "attention.k_norm.weight": (g.head_dim,),
            "attention_norm.weight": (h,),
            "post_attention_norm.weight": (h,),
            "post_attention_residual.scale": (h,),
            FFN_NORM: (h,),
            "post_ffn_norm.weight": (h,),
            "post_ffn_residual.scale": (h,),
            "feed_forward.up.weight": (g.dense_ff, h),
            "feed_forward.down.weight": (h, g.dense_ff),
            "feed_forward.gate_kernel": (g.n_expert, h),
            "feed_forward.router_bias": (g.n_expert,),
            "feed_forward.expert_output_norm.scale": (g.n_expert, h),
            "feed_forward.shared_up_proj": (g.shared_ff, h),   # model shapes, [out, in]; orientation.py says how
            "feed_forward.shared_down_proj": (h, g.shared_ff),   # the checkpoint stores each
            "feed_forward.shared_expert_output_norm.scale": (h,),
        }
        if sub not in shapes:
            raise S.ConvertError(f"no expected shape for {key}")
        return list(O.stored_shape(ARCH, sub, shapes[sub]))

    def _form_and_ne(self, src: str, form: str, shape: list):
        """The stored form and GGUF ne of a tensor of checkpoint shape ``shape``: the declared orientation decides, not
        the table's form, so an [in, out] tensor becomes bf16_t / q8_t (transposed to [out, in], ne = its own shape)."""
        key = _key_of(src)
        in_out = len(shape) == 2 and O.is_in_out(ARCH, key)
        if form == "q8_t":
            raise S.ConvertError(f"{src}: q8_t is a stored form this method picks, not one a table may declare")
        if form == "bf16_t" and not in_out:
            raise S.ConvertError(f"{src}: form {form} transposes, but orientation.py does not list {key} as stored [in, out]")
        if in_out:
            if form not in ("proj", "bf16_t"):
                raise S.ConvertError(f"{src}: orientation.py lists it as stored [in, out], but form {form} cannot transpose")
            if form == "proj" and self.core_q8:
                _need_q8_cols(src, shape[0])   # transposed to [out, in]: Q8_0 blocks run along in = shape[0]
                return "q8_t", shape
            return "bf16_t", shape           # stored [out, in] row-major, so ne = [in, out], the checkpoint's own shape
        ne = list(reversed(shape))           # GGUF order: innermost first
        if form != "proj":
            return form, ne
        if self.core_q8:
            _need_q8_cols(src, ne[0])
            return "q8", ne
        return "bf16", ne

    def _add(self, gname: str, form: str, src: str):
        if gname in self.tensors:
            raise S.ConvertError(f"two checkpoint tensors map to {gname}")
        shape = list(self._shape_of(src))
        form, ne = self._form_and_ne(src, form, shape)
        src_dtype = "F32" if form in ("f32", "f32_bf16") else "BF16"
        self.ck.need(src, src_dtype, shape)
        self.tensors[gname] = Tensor(gname, form, src, ne, src_dtype)

    def _check_complete(self):
        need = [(r[0], k) for k, r in GLOBAL.items()]
        for l in range(self.g.n_layers):
            for table in (LAYER, LAYER_DENSE if l < self.g.n_dense else LAYER_MOE):
                need += [(f"blk.{l}.{r[0]}", f"layers.{l}.{k}") for k, r in table.items()]
        missing = [f"{src} ({name})" for name, src in need if name not in self.tensors]
        if missing:
            raise S.ConvertError(f"checkpoint lacks {len(missing)} required tensors: " + ", ".join(missing[:8]))

    def chunks(self, name: str, pool=None, depth: int = 32):
        """The tensor's bytes a row range at a time, so no tensor is held whole twice."""
        t = self.tensors[name]
        p, off, _, shape, n = self.ck.t[t.src]
        rows, cols = (shape[0], int(np.prod(shape[1:]))) if len(shape) > 1 else (1, shape[0])
        if t.form in ("bf16_t", "q8_t"):
            u = np.frombuffer(_pread_bytes(str(p), off, n), dtype="<u2").reshape(shape)
            f = S._bf16_to_f32(u)            # once, for the finite check and for Q8_0
            _finite(f, name)
            yield np.ascontiguousarray(u.T).tobytes() if t.form == "bf16_t" else S.q8_0(np.ascontiguousarray(f.T))
            return
        size, dt = (4, "<f4") if t.src_dtype == "F32" else (2, "<u2")
        step = max(1, ROWS_PER_JOB // cols)
        if t.form == "q8" and pool is not None:
            yield from _q8_pooled(name, str(p), off, (rows, cols, size, step), pool, depth)
            return
        for r0 in range(0, rows, step):
            raw = np.frombuffer(_pread_bytes(str(p), off + r0 * cols * size, min(step, rows - r0) * cols * size),
                                dtype=dt)
            if t.form == "bf16":
                _finite(S._bf16_to_f32(raw), name)
                yield raw.tobytes()
            elif t.form == "f32":
                _finite(raw, name)
                yield raw.tobytes()
            elif t.form == "f32_bf16":
                _finite(raw, name)
                b = Q.bf16_round(raw.astype(np.float64))
                _finite(S._bf16_to_f32(b), name)
                yield b.tobytes()
            else:                               # q8 without a pool
                x = S._bf16_to_f32(raw)
                _finite(x, name)
                yield S.q8_0(x)


def _q8_pooled(name, path, off, geom, pool, depth):
    """Q8_0 rows of one tensor quantized on the pool, in order. geom = (rows, cols, bytes per value, rows per job)."""
    rows, cols, size, step = geom
    jobs = (("q8_0", path, off + r0 * cols * size, min(step, rows - r0), cols) for r0 in range(0, rows, step))
    for b in S.bounded_imap(pool, _job, jobs, depth):
        if isinstance(b, str):
            raise S.ConvertError(f"{name}: {b}")
        yield b


def _finite(x: np.ndarray, name: str) -> None:
    if not np.isfinite(x).all():
        raise S.ConvertError(f"{name} has a non-finite value")


def _job(args):
    kind = args[0]
    if kind == "experts":
        _, batch, pad = args
        out = []
        for l, e, spec in batch:
            for wp, woff, wn, sp, soff, sn, rows, cols in spec:
                codes = np.frombuffer(_pread_bytes(wp, woff, wn), dtype=np.uint8).reshape(rows, cols // 2)
                scales = np.frombuffer(_pread_bytes(sp, soff, sn), dtype=np.uint8).reshape(rows, cols // 32)
                if (scales == 255).any():
                    return f"layer {l} expert {e}: UE8M0 scale byte 255 (NaN)"
                out.append(mxfp4_rows(codes, scales).tobytes())
            out.append(bytes(pad))
        return b"".join(out)
    if kind == "q8_0":
        _, path, off, rows, cols = args
        x = S._bf16_to_f32(np.frombuffer(_pread_bytes(path, off, rows * cols * 2), dtype="<u2"))
        if not np.isfinite(x).all():
            return "a non-finite BF16 value"
        return S.q8_0(x)
    return f"unknown job {kind}"


def cache_block_bytes(g: Geometry) -> int:
    """The cache block size this geometry's expert blobs are cut at, or 0 when they are not cut at all.

    A block is 16 up rows or 32 down rows of MXFP4 (one contiguous 4 KiB-aligned read), so a geometry whose rows do not
    tile a block, or whose blob is not a whole number of blocks, has no block size: its pack is served by whole experts.
    """
    if g.hidden % 32 or g.ff % 32:   # a row of MXFP4 is whole 32-value groups, or it is not cut into blocks
        return 0
    up_row = g.hidden // 32 * 17
    dn_row = g.ff // 32 * 17
    if up_row * CACHE_BLOCK_UP_ROWS != CACHE_BLOCK_BYTES or dn_row * CACHE_BLOCK_DOWN_ROWS != CACHE_BLOCK_BYTES:
        return 0
    up_bytes = g.ff * up_row
    dn_bytes = g.hidden * dn_row
    raw = up_bytes + dn_bytes
    blob = -(-raw // BLOB_ALIGN) * BLOB_ALIGN
    return CACHE_BLOCK_BYTES if blob % CACHE_BLOCK_BYTES == 0 else 0


def cache_block_kv(g: Geometry) -> dict:
    """The pack metadata that states this geometry's cache block size: {CACHE_BLOCK_KEY: size}, or {} with a notice on
    stderr when the expert rows do not fill whole blocks (the pack is then served by whole experts, without the block
    cache)."""
    block = cache_block_bytes(g)
    if block:
        return {CACHE_BLOCK_KEY: block}
    print(f"note: no {CACHE_BLOCK_KEY} written: the expert rows do not fill whole {CACHE_BLOCK_BYTES}-byte blocks, "
          "so this pack is served by whole experts only (no block cache)", file=sys.stderr)
    return {}


def model_kv(ck: ErgoCheckpoint, name: str) -> dict:
    c = ck.config
    g = Geometry(c)
    A = ARCH + "."
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) \
        if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    if "license" in card:
        kv["general.license"] = card["license"]
    if "license_name" in card:
        kv["general.license.name"] = card["license_name"]
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    kv["general.sampling.top_k"] = int(gen.get("top_k", 0))
    kv.update({
        A + "block_count": g.n_layers,
        A + "context_length": g.ctx,
        A + "embedding_length": g.hidden,
        A + "vocab_size": g.vocab,
        A + "attention.layer_norm_rms_epsilon": C.f32(g.eps),
        A + "attention.head_count": g.n_heads,
        A + "attention.head_count_kv": g.n_kv,
        A + "attention.key_length": g.head_dim,
        A + "attention.value_length": g.head_dim,
        A + "attention.sliding_window": g.window,
        A + "attention.global_every_n_layers": g.global_every,
        A + "rope.dimension_count": g.head_dim,
        A + "rope.freq_base": C.f32(g.theta),
        A + "first_dense_blocks": g.n_dense,
        A + "feed_forward_length": g.dense_ff,
        A + "expert_count": g.n_expert,
        A + "expert_used_count": g.top_k,
        A + "expert_shared_count": 1,
        A + "expert_feed_forward_length": g.ff,
        A + "expert_shared_feed_forward_length": g.shared_ff,
        A + "expert_routed_scaling_factor": C.f32(g.scaling),
        "general.file_type": MXFP4,
        "general.quantization_version": 2,
    })
    # The model-neutral key every MoE model's pack states its cache block size under (the loader refuses a pack whose
    # size is not its own build's, and reads the ergo-era key of packs written before this name).
    kv.update(cache_block_kv(g))
    tk = G4.tokenizer_kv(ck)                       # gemma4's SentencePiece-style tables, under the ergo pre name
    tk["tokenizer.ggml.pre"] = ARCH
    kv.update(tk)
    return kv


def _write_experts(job, experts, pool) -> None:
    job.chunks("experts", experts.chunks(pool), experts.total)
    if job.w.entries[-1][2] != experts.total:
        raise S.ConvertError(f"experts: {job.w.entries[-1][2]} bytes written, {experts.total} planned")
    job.bytes("experts.layout", experts.layout_text())


def _write_gguf(job, plan, pool) -> dict:
    """The gguf section; returns the meta tensor table."""
    t = time.time()
    names = list(plan.tensors)
    parts = [Stream(plan.tensors[n].expected_bytes(), plan.chunks(n, pool)) for n in names]
    offs = job.w.add_parts("gguf", parts, TENSOR_ALIGN)
    planned_offs, planned = gguf_layout(plan)   # the size pass planned with it: the write must not drift
    if job.w.entries[-1][2] != planned:
        raise S.ConvertError(f"gguf: {job.w.entries[-1][2]} bytes written, {planned} planned")
    if offs != planned_offs:
        raise S.ConvertError(f"gguf: tensor offsets {offs[:4]}, planned {planned_offs[:4]} (first four)")
    job._report("gguf", job.w.entries[-1][2], time.time() - t)
    return {n: {"type": plan.tensors[n].type_name, "type_id": plan.tensors[n].type_id,
                "shape": [int(d) for d in plan.tensors[n].ne], "bytes": plan.tensors[n].expected_bytes(), "offset": off}
            for n, off in zip(names, offs)}


def _meta(a, ck, kv, tens, plan, name, fingerprint) -> dict:
    card = C.front_matter(ck.dir / "README.md")
    sources = [{"path": p.name, "size": p.stat().st_size,
                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.files]
    return {
        "format": "basalt", "version": 2, "name": name, "arch": ARCH,
        "converter": {"tool": "tools/convert/convert.py"},
        "sources": sources, "gguf_kv": kv, "tensors": tens,
        "license": {"name": card.get("license_name", card.get("license", ""))},
        "hf_config": ck.config,
        "checkpoint": {
            "dir": pathlib.Path(a.checkpoint).name,
            "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
            "experts_mxfp4": "up / down E2M1 nibbles + UE8M0 scales repacked bit-exact to ggml MXFP4 (type 39), "
                             "one [up | down] blob per expert zero-padded to a multiple of 4096 bytes",
            "core_q8": bool(a.core_q8),
            "transforms": {k: METHODS[k] for k in sorted({t_.form for t_ in plan.tensors.values()})},
        },
    }


def check_core_q8(a, ap, model_type: str) -> None:
    """--core-q8 only means something for an ergo checkpoint."""
    if a.core_q8 and model_type != ARCH:
        ap.error("--core-q8 goes with an ergo checkpoint")


def gguf_layout(plan) -> tuple[list[int], int]:
    """The gguf section's size: the tensor payloads only (the GGUF key-values and the tensor table live in the meta
    section), laid out by model_file.parts_layout as add_parts writes them; _write_gguf checks it against the write."""
    return parts_layout([t_.expected_bytes() for t_ in plan.tensors.values()], TENSOR_ALIGN)


def size_plan(plan, experts) -> list[tuple[str, int]]:
    """The sizes the large sections will have, from the plan alone (nothing read or written)."""
    return [("experts", experts.total), ("gguf", gguf_layout(plan)[1])]


def build(a, Job, fingerprint, die) -> None:
    out = pathlib.Path(a.out)
    warm = getattr(a, "warm_format", None)              # --warm-format NAME, or None
    if out.exists() and not a.force and not a.dry_run:   # first, before the checkpoint scan (a dry run writes nothing)
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = ErgoCheckpoint(a.checkpoint)
        plan = Plan(ck, core_q8=bool(a.core_q8))
        experts = Experts(ck)
        name = a.name or "Amazon Ergo MXFP4"
        kv = model_kv(ck, name)
        WF.apply_warm_format(kv, warm)   # the warm-tier choice, when one was asked for
    except S.ConvertError as e:
        die(str(e))
    sizes = size_plan(plan, experts)   # the size pass, before anything is written
    refusal = check_part_limit(sizes, a.part_limit_bytes)
    if a.dry_run:
        print_size_plan(sizes, a.part_limit_bytes, refusal)
    if refusal:
        die(refusal)
    if a.dry_run:
        if note := WF.recorded_note(warm, dry_run=True):
            print(note, flush=True)
        return

    def body(job):
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            S.announce_sections()
            P.write_tokenizer_sections(job, kv, pathlib.Path(tmp))
            _write_experts(job, experts, pool)
            tens = _write_gguf(job, plan, pool)
            meta = _meta(a, ck, kv, tens, plan, name, fingerprint)
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    job = P.write_staged_pack(out, a.force, Job, die, body)
    print(S.done_line(job, out, time.time() - job.t0), flush=True)
    if note := WF.recorded_note(warm):   # only once the pack is in place
        print(note, flush=True)
