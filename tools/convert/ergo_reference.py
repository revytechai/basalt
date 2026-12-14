"""A numpy reference forward for an ergo pack (tools/convert/checkpoint_ergo.py): a prefill over a token list, the
logits of every position. The oracle the CUDA engine's ergo kernels are checked against.

It reads the pack's own tensors (BF16, F32 and Q8_0 widened to float32, each expert's MXFP4 blob dequantized) and runs
the model of transformers' models/ergo/modeling_ergo.py in float64, rounding where the reference rounds:

  * the BF16 branch (attention, the dense MLP, the shared and routed experts) rounds every product to BF16, as the
    reference's BF16 tensors do;
  * the RMS norms, the residual gates and the residual stream stay float32 (the reference's FP32 modules), and the
    head is one float32 matmul of BF16 operands;
  * attention is the eager path: float32 softmax, attention weights rounded to BF16. A sliding layer sees the last
    `local_attention_window` tokens and takes the interleaved rotary embedding; a global layer (layer i when
    (i + 1) % global_every_n_layers == 0) sees the whole prefix and takes no position embedding;
  * routing is sigmoid, top-k on (score + bias), weights the scores normalized and scaled, rounded to BF16.

The reference's own accumulation order is not reproduced (float64 sums, not float32), so the logits agree with
transformers' to a few BF16 steps, not bit for bit. Needs numpy.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import model_sections as S  # noqa: E402
from checkpoint_ernie55 import _pread_bytes, mxfp4_dequant  # noqa: E402
from model_file import ModelFile  # noqa: E402

ROW_BYTES = {"BF16": lambda c: 2 * c, "F32": lambda c: 4 * c, "Q8_0": lambda c: c // 32 * 34}


def bf16(x: np.ndarray) -> np.ndarray:
    """float64 values rounded to BF16 (nearest, ties to even), held in float64."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    y = np.ldexp(np.round(m * 256.0), e - 8).astype(np.float32)      # 8 significant bits: exact in float32
    u = (y.view(np.uint32) >> np.uint32(16)).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32).astype(np.float64)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """F.rms_norm: x / sqrt(mean(x^2) + eps) * weight, the weight applied in float32."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def relu2(x: np.ndarray) -> np.ndarray:
    """The reference's relu^2 activation, rounded as the BF16 tensor it runs on."""
    return bf16(np.maximum(x, 0.0) ** 2)


def residual_gate(branch: np.ndarray, residual: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """ErgoResidualGate: branch * sigmoid(w) + residual * sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2)."""
    branch_gate = 1.0 / (1.0 + np.exp(-weight))
    residual_gate = np.sqrt(1.0 + branch_gate) * np.exp(-0.5 * np.logaddexp(0.0, weight))
    return branch_gate * branch + residual_gate * residual


class Pack:
    """An ergo pack's tensors: gguf tensors by name, expert blobs by (layer, expert)."""

    def __init__(self, path):
        self.mf = ModelFile(str(path))
        self.meta = json.loads(self.mf.read("meta").decode("utf-8"))
        if self.meta.get("arch") != "ergo":
            raise ValueError(f"{path}: a {self.meta.get('arch')!r} pack, not ergo")
        self.kv = self.meta["gguf_kv"]
        self.tensors = self.meta["tensors"]
        self.gguf_off = self.mf.section("gguf")[0]
        self.exp_off = self.mf.section("experts")[0]
        self.layers: dict[int, tuple[int, int]] = {}
        for line in self.mf.read("experts.layout").decode("utf-8").splitlines():
            if not line.startswith("#"):
                layer, _gu, _dn, off, blob = (int(x) for x in line.split())
                self.layers[layer] = (off, blob)
        self._cache: dict[str, np.ndarray] = {}

    def tensor(self, name: str, rows: list[int] | None = None) -> np.ndarray:
        """A gguf tensor as float32 [rows, columns] (GGUF ne is [columns, rows]); `rows` reads only those rows."""
        if name in self._cache:
            return self._cache[name]
        info = self.tensors[name]
        ne = info["shape"]
        cols, n_rows = (ne[0], ne[1]) if len(ne) == 2 else (ne[0], 1)
        size = ROW_BYTES[info["type"]](cols)
        want = range(n_rows) if rows is None else rows
        raw = b"".join(_pread_bytes(str(self.mf.path), self.gguf_off + info["offset"] + r * size, size)
                       for r in want)
        if info["type"] == "BF16":
            x = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
        elif info["type"] == "F32":
            x = np.frombuffer(raw, dtype="<f4")
        elif info["type"] == "Q8_0":
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            d = np.frombuffer(b[:, :2].tobytes(), dtype="<f2").astype(np.float32).reshape(-1, 1)
            x = (np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(np.float32) * d).reshape(-1)
        else:
            raise ValueError(f"{name}: {info['type']} is not a type the reference reads")
        x = x.reshape(len(want), cols).astype(np.float32, copy=True)
        if rows is None:
            self._cache[name] = x
        return x

    def forget(self, prefix: str) -> None:
        """Drop the cached tensors whose name starts with `prefix` (a layer's, once it has been run)."""
        for name in [n for n in self._cache if n.startswith(prefix)]:
            del self._cache[name]

    def expert(self, layer: int, expert: int, hidden: int, ff: int) -> tuple[np.ndarray, np.ndarray]:
        """Expert `expert` of `layer`: its up [ff, hidden] and down [hidden, ff] matrices, dequantized from MXFP4."""
        off, blob = self.layers[layer]
        up_bytes, dn_bytes = ff * (hidden // 32 * 17), hidden * (ff // 32 * 17)
        raw = _pread_bytes(str(self.mf.path), self.exp_off + off + expert * blob, up_bytes + dn_bytes)
        up = mxfp4_dequant(np.frombuffer(raw[:up_bytes], dtype=np.uint8), hidden)
        dn = mxfp4_dequant(np.frombuffer(raw[up_bytes:], dtype=np.uint8), ff)
        return up, dn


class ErgoReference:
    """The reference forward of one ergo pack."""

    def __init__(self, path):
        self.pack = pack = Pack(path)
        kv, A = pack.kv, "ergo."
        self.n_layers = int(kv[A + "block_count"])
        self.hidden = int(kv[A + "embedding_length"])
        self.n_heads = int(kv[A + "attention.head_count"])
        self.n_kv = int(kv[A + "attention.head_count_kv"])
        self.head_dim = int(kv[A + "attention.key_length"])
        self.window = int(kv[A + "attention.sliding_window"])
        self.global_every = int(kv[A + "attention.global_every_n_layers"])
        self.eps = float(kv[A + "attention.layer_norm_rms_epsilon"])
        self.theta = float(kv[A + "rope.freq_base"])
        self.n_dense = int(kv[A + "first_dense_blocks"])
        self.ff = int(kv[A + "expert_feed_forward_length"])
        self.top_k = int(kv[A + "expert_used_count"])
        self.scaling = float(kv[A + "expert_routed_scaling_factor"])
        self.attn_scale = self.head_dim ** -0.5

    def is_global(self, layer: int) -> bool:
        return (layer + 1) % self.global_every == 0

    def rope(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """cos and sin of the interleaved rotary embedding, in float64 angles rounded to float32 as the reference's."""
        inv_freq = 1.0 / (self.theta ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / self.head_dim))
        emb = np.repeat(positions[:, None].astype(np.float64) * inv_freq[None, :], 2, axis=-1)
        cos = np.cos(emb).astype(np.float32).astype(np.float64)
        sin = np.sin(emb).astype(np.float32).astype(np.float64)
        return cos, sin

    def attention(self, x: np.ndarray, weight: np.ndarray, positions: np.ndarray, is_global: bool, b: str) -> np.ndarray:
        """The reference's attention branch of layer `b`: x is the BF16-rounded normalized input [T, hidden], the
        output BF16."""
        pack, t_len = self.pack, x.shape[0]
        hd, nh, nkv = self.head_dim, self.n_heads, self.n_kv
        qkv = bf16(x @ weight.T.astype(np.float64))
        q = qkv[:, :nh * hd].reshape(t_len, nh, hd)
        k = qkv[:, nh * hd:(nh + nkv) * hd].reshape(t_len, nkv, hd)
        v = qkv[:, (nh + nkv) * hd:].reshape(t_len, nkv, hd)
        q = bf16(rms_norm(q, pack.tensor(b + "attn_q_norm.weight"), self.eps))
        k = bf16(rms_norm(k, pack.tensor(b + "attn_k_norm.weight"), self.eps))
        if not is_global:
            cos, sin = self.rope(positions)
            rot_q = np.stack([-q[..., 1::2], q[..., 0::2]], axis=-1).reshape(q.shape)
            rot_k = np.stack([-k[..., 1::2], k[..., 0::2]], axis=-1).reshape(k.shape)
            q = bf16(q * cos[:, None, :] + rot_q * sin[:, None, :])
            k = bf16(k * cos[:, None, :] + rot_k * sin[:, None, :])
        q = q.transpose(1, 0, 2)                       # [heads, T, head_dim]
        k = np.repeat(k.transpose(1, 0, 2), nh // nkv, axis=0)
        v = np.repeat(v.transpose(1, 0, 2), nh // nkv, axis=0)
        scores = bf16(bf16(q @ k.transpose(0, 2, 1)) * self.attn_scale)
        i, j = positions[:, None], positions[None, :]
        allowed = j <= i
        if not is_global:
            allowed = allowed & ((i - j) < self.window)
        scores = np.where(allowed[None], scores, -np.inf)
        weights = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        weights = bf16(weights / np.sum(weights, axis=-1, keepdims=True))
        out = bf16(weights @ v).transpose(1, 0, 2).reshape(t_len, nh * hd)
        return bf16(out @ pack.tensor(b + "attn_output.weight").T.astype(np.float64))

    def moe(self, x: np.ndarray, b: str, layer: int) -> np.ndarray:
        """The reference's MoE branch of layer `b`: the routed experts (MXFP4 blobs) and the shared expert, BF16 out."""
        pack = self.pack
        t_len, hidden = x.shape
        scores = 1.0 / (1.0 + np.exp(-(x @ pack.tensor(b + "ffn_gate_inp.weight").T.astype(np.float64))))
        bias = pack.tensor(b + "exp_probs_b.bias").reshape(-1)
        order = np.argsort(-(scores + bias), axis=-1, kind="stable")[:, :self.top_k]
        w = np.take_along_axis(scores, order, axis=1)
        w = bf16(w / (w.sum(axis=1, keepdims=True) + 1e-20) * self.scaling)
        out_norm = pack.tensor(b + "exp_out_norm.weight")
        out = np.zeros((t_len, hidden))
        for t in range(t_len):
            for j in range(self.top_k):
                e = int(order[t, j])
                up, dn = pack.expert(layer, e, hidden, self.ff)
                y = relu2(bf16(x[t] @ up.T.astype(np.float64)))
                y = bf16(y @ dn.T.astype(np.float64))
                out[t] += w[t, j] * bf16(rms_norm(y, out_norm[e], self.eps))
        routed = bf16(out)
        s = relu2(bf16(x @ pack.tensor(b + "ffn_up_shexp.weight").T.astype(np.float64)))
        s = bf16(s @ pack.tensor(b + "ffn_down_shexp.weight").T.astype(np.float64))
        return bf16(routed + bf16(rms_norm(s, pack.tensor(b + "ffn_shexp_norm.weight"), self.eps)))

    def forward(self, tokens) -> np.ndarray:
        """The logits [len(tokens), vocab] of a prefill over `tokens`."""
        pack = self.pack
        ids = [int(t) for t in tokens]
        positions = np.arange(len(ids))
        h = pack.tensor("token_embd.weight", ids).astype(np.float64)
        for layer in range(self.n_layers):
            b = f"blk.{layer}."
            residual = h
            x = bf16(rms_norm(h, pack.tensor(b + "attn_norm.weight"), self.eps))
            x = self.attention(x, pack.tensor(b + "attn_qkv.weight"), positions, self.is_global(layer), b)
            h = residual_gate(rms_norm(x, pack.tensor(b + "attn_post_norm.weight"), self.eps), residual,
                              pack.tensor(b + "attn_residual_gate.weight"))
            residual = h
            x = bf16(rms_norm(h, pack.tensor(b + "ffn_norm.weight"), self.eps))
            if layer < self.n_dense:
                x = bf16(relu2(bf16(x @ pack.tensor(b + "ffn_up.weight").T.astype(np.float64)))
                         @ pack.tensor(b + "ffn_down.weight").T.astype(np.float64))
            else:
                x = self.moe(x, b, layer)
            h = residual_gate(rms_norm(x, pack.tensor(b + "ffn_post_norm.weight"), self.eps), residual,
                              pack.tensor(b + "ffn_residual_gate.weight"))
            pack.forget(b)
        h = rms_norm(h, pack.tensor("output_norm.weight"), self.eps)
        return bf16(h) @ pack.tensor("output.weight").T.astype(np.float64)
