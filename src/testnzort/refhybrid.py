"""A small, plain numpy implementation of the LFM2 forward pass, beside refmodel.py: the reference for ``hybrid``.

It follows the published definition: pre-norm blocks with RMS norm; attention with an RMS norm on each head's query and
key and rotary positions on half-split pairs; a gated convolution out(c(x) * conv(b(x) * v(x))), causal, over
conv_L_cache positions, with zeros before the start; a SiLU-gated MLP.

It keeps state the way an engine does (the last conv_L_cache - 1 inputs of each convolution, the keys and values of
each attention block), so that what a lost state or a context shift does to a reply can be computed as well.
"""
from __future__ import annotations

import numpy as np

from .refmodel import _rms, _rope


class Session:
    """One sequence. feed() runs tokens through the model and returns the logits of the positions asked for."""

    def __init__(self, config: dict, tensors: dict):
        self.c, self.t = config, tensors
        self.pos = np.zeros(0)                              # position of every token still in the attention cache
        self.next = 0
        self.conv: dict[int, np.ndarray] = {}
        self.kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        hd = config["hidden_size"] // config["num_attention_heads"]
        self.theta = config["rope_theta"] ** (-np.arange(hd // 2, dtype=np.float64) / (hd // 2))
        self.clear_conv()

    def clear_conv(self):
        """Set the convolutions' state to zeros, as at the start of a sequence."""
        c = self.c
        self.conv = {i: np.zeros((c["conv_L_cache"] - 1, c["hidden_size"]), np.float32) for i, k in enumerate(c["layer_types"]) if k == "conv"}

    def shift(self, keep: int, discard: int):
        """A context shift: forget the tokens at keep .. keep + discard - 1 and move the later ones down. A convolution's
        state has no positions, so nothing happens to it."""
        stay = (self.pos < keep) | (self.pos >= keep + discard)
        self.kv = {i: (k[stay], v[stay]) for i, (k, v) in self.kv.items()}
        pos = self.pos[stay]
        self.pos = np.where(pos >= keep + discard, pos - discard, pos)
        self.next -= discard

    def feed(self, ids: list[int], out: list[int] | None = None) -> np.ndarray:
        c, T, n = self.c, self.t, len(ids)
        new = np.arange(self.next, self.next + n, dtype=np.float64)
        self.pos, self.next = np.concatenate([self.pos, new]), self.next + n
        blind = self.pos[None, :] > new[:, None]            # (new positions, all positions): what lies in the future
        h, eps = T["model.embed_tokens.weight"][np.asarray(ids)].astype(np.float32), c["norm_eps"]
        for i, kind in enumerate(c["layer_types"]):
            p = f"model.layers.{i}."
            x = _rms(h, T[p + "operator_norm.weight"], eps)
            h = h + (self._conv(i, p + "conv.", x) if kind == "conv" else self._attention(i, p + "self_attn.", x, new, blind, eps))
            x = _rms(h, T[p + "ffn_norm.weight"], eps)
            g = x @ T[p + "feed_forward.w1.weight"].T
            h = h + ((g / (1.0 + np.exp(-g))) * (x @ T[p + "feed_forward.w3.weight"].T)) @ T[p + "feed_forward.w2.weight"].T
        x = _rms(h[[n - 1] if out is None else out], T["model.embedding_norm.weight"], eps)
        return x @ T["lm_head.weight"].T

    def _conv(self, i, p, x):
        before, after, v = np.split(x @ self.t[p + "in_proj.weight"].T, 3, axis=-1)
        seen = np.concatenate([self.conv[i], before * v])   # the state, then one row per new position
        kernel = self.t[p + "conv.weight"][:, 0, :]         # (hidden, width), oldest position first
        width, n = kernel.shape[1], len(x)
        y = sum(seen[k:k + n] * kernel[:, k] for k in range(width))
        self.conv[i] = seen[n:]
        return (after * y) @ self.t[p + "out_proj.weight"].T

    def _attention(self, i, p, x, new, blind, eps):
        n, H = x.shape
        heads = self.c["num_attention_heads"]
        q, k, v = ((x @ self.t[p + f"{m}_proj.weight"].T).reshape(n, heads, H // heads) for m in "qkv")
        q, k = _rms(q, self.t[p + "q_layernorm.weight"], eps), _rms(k, self.t[p + "k_layernorm.weight"], eps)
        if i in self.kv:
            k, v = np.concatenate([self.kv[i][0], k]), np.concatenate([self.kv[i][1], v])
        self.kv[i] = (k, v)                                 # keys are kept without their positions, which may still move
        s = np.einsum("thd,uhd->htu", _rope(q, new, self.theta), _rope(k, self.pos, self.theta)) / np.sqrt(H // heads)
        s = np.where(blind[None], -np.inf, s)
        w = np.exp(s - s.max(-1, keepdims=True))
        w = (w / w.sum(-1, keepdims=True)).astype(np.float32)
        return np.einsum("htu,uhd->thd", w, v).reshape(n, H) @ self.t[p + "out_proj.weight"].T


def forward(config: dict, tensors: dict, ids: list[int], positions_out: list[int] | None = None) -> np.ndarray:
    """Logits (len(positions_out), vocab) of one pass over the whole context, like refmodel.forward."""
    return Session(config, tensors).feed(ids, positions_out)
