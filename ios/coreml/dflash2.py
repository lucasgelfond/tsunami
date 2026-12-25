"""A DFlash2 drafter's weights and geometry, and its math in plain float32, which the Core ML model is checked against."""
import json
import struct

import numpy as np


class Draft:
    def __init__(self, path, block=16, theta=1e6):
        self.file = np.memmap(path, np.uint8, "r")
        size = struct.unpack("<Q", self.file[:8].tobytes())[0]
        self.header = json.loads(self.file[8 : 8 + size].tobytes())
        self.start = 8 + size
        self.hidden, self.taps_width = self.shape("fc.weight")
        self.layers = sum(f"layers.{i}.self_attn.q_proj.weight" in self.header for i in range(64))
        self.head = self.shape("layers.0.self_attn.k_layernorm.weight")[0]
        self.heads = self.shape("layers.0.self_attn.q_proj.weight")[0] // self.head
        self.kv_heads = self.shape("layers.0.self_attn.k_proj.weight")[0] // self.head
        self.inter = self.shape("layers.0.mlp.w1.weight")[0]
        self.kernel = self.shape("layers.0.attention_conv.base_kernel")[1]
        self.groups = self.shape("layers.0.attention_conv.kernel_projection.weight")[0] // (2 * self.kernel)
        self.rank = self.shape("candidate_selector.hidden_projection.weight")[0]
        self.block, self.theta = block, theta

    def shape(self, name):
        return self.header[name]["shape"]

    def read(self, name):
        info = self.header[name]
        a, b = info["data_offsets"]
        assert info["dtype"] == "BF16", info["dtype"]
        half = np.frombuffer(self.file[self.start + a : self.start + b].tobytes(), np.uint16)
        return (half.astype(np.uint32) << 16).view(np.float32).reshape(info["shape"])

    def rope(self, positions):
        """cos and sin, (positions, head / 2)."""
        freqs = self.theta ** (-np.arange(0, self.head, 2) / self.head)
        angle = np.outer(positions, freqs)
        return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def rms(x, weight, eps=1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * weight


class Reference:
    """One stream. Rows are tokens."""

    def __init__(self, draft):
        self.d = draft
        self.w = {name: draft.read(name) for name in draft.header if name != "__metadata__" and "codebook" not in name}
        self.k = [np.zeros((draft.kv_heads, 0, draft.head), np.float32) for _ in range(draft.layers)]
        self.v = [k.copy() for k in self.k]

    def _heads(self, x, count):
        return x.reshape(len(x), count, self.d.head).transpose(1, 0, 2)

    def _turn(self, x, cos, sin):
        a, b = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2], out[..., 1::2] = a * cos - b * sin, b * cos + a * sin
        return out

    def _conv(self, name, x):
        d, base = self.d, self.w[f"{name}.base_kernel"]
        moving = (x @ self.w[f"{name}.kernel_projection.weight"].T).reshape(len(x), 2, d.kernel, d.groups)
        kernel = base[None] + np.repeat(moving, d.hidden // d.groups, -1)

        def run(half, y):
            return sum(kernel[:, half, o] * np.pad(y, ((o, 0), (0, 0)))[: len(y)] for o in range(d.kernel))

        return run

    def step(self, taps, start, x, x_start):
        d, w = self.d, self.w
        if len(taps):
            context = rms(taps @ w["fc.weight"].T, w["hidden_norm.weight"])
            cos, sin = d.rope(np.arange(start, start + len(taps)))
            for i in range(d.layers):
                p = f"layers.{i}.self_attn."
                k = rms(self._heads(context @ w[p + "k_proj.weight"].T, d.kv_heads), w[p + "k_layernorm.weight"])
                self.k[i] = np.concatenate([self.k[i], self._turn(k, cos, sin)], 1)
                self.v[i] = np.concatenate([self.v[i], self._heads(context @ w[p + "v_proj.weight"].T, d.kv_heads)], 1)
        cos, sin = d.rope(np.arange(x_start, x_start + len(x)))
        h = x
        for i in range(d.layers):
            p = f"layers.{i}."
            a = p + "self_attn."
            n = rms(h, w[p + "input_layernorm.weight"])
            conv = self._conv(p + "attention_conv", n)
            y = conv(0, n)
            q = self._turn(rms(self._heads(y @ w[a + "q_proj.weight"].T, d.heads), w[a + "q_layernorm.weight"]), cos, sin)
            k = self._turn(rms(self._heads(y @ w[a + "k_proj.weight"].T, d.kv_heads), w[a + "k_layernorm.weight"]), cos, sin)
            v = self._heads(y @ w[a + "v_proj.weight"].T, d.kv_heads)
            share = d.heads // d.kv_heads
            k = np.repeat(np.concatenate([self.k[i], k], 1), share, 0)
            v = np.repeat(np.concatenate([self.v[i], v], 1), share, 0)
            score = q @ k.transpose(0, 2, 1) / np.sqrt(d.head)
            score = np.exp(score - score.max(-1, keepdims=True))
            out = (score / score.sum(-1, keepdims=True) @ v).transpose(1, 0, 2).reshape(len(x), -1)
            h = h + conv(1, out @ w[a + "out_proj.weight"].T)
            n = rms(h, w[p + "post_attention_layernorm.weight"])
            conv = self._conv(p + "mlp_conv", n)
            y = conv(0, n)
            gate = y @ w[p + "mlp.w1.weight"].T
            out = (gate / (1 + np.exp(-gate)) * (y @ w[p + "mlp.w3.weight"].T)) @ w[p + "mlp.w2.weight"].T
            h = h + conv(1, out)
        h = rms(h, w["norm.weight"])[1:]
        return h, h @ w["candidate_selector.hidden_projection.weight"].T
