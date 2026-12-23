"""A small, plain numpy implementation of the Llama forward pass.

It exists so that an instrument can be checked against its designed function without any inference engine or deep
learning library, and so that there is a third, independent implementation to compare engines with. It follows the
Hugging Face definition (pre-norm blocks, RMS norm, rotary positions on half-split pairs, SiLU-gated MLP).
"""
from __future__ import annotations

import numpy as np


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def _rope(x, pos, theta):
    """x: (T, heads, head_dim). Rotate each (i, i + head_dim/2) pair by pos * theta[i]."""
    half = x.shape[-1] // 2
    ang = pos[:, None] * theta[None, :]                       # (T, half)
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1).astype(np.float32)


def forward(config: dict, tensors: dict, ids: list[int], positions_out: list[int] | None = None) -> np.ndarray:
    """Logits (len(positions_out), vocab) for the given token ids. positions_out defaults to the last position only."""
    T, H, heads = len(ids), config["hidden_size"], config["num_attention_heads"]
    hd, eps = H // heads, config["rms_norm_eps"]
    theta = (config["rope_theta"] ** (-np.arange(hd // 2, dtype=np.float64) / (hd // 2))).astype(np.float64)
    pos = np.arange(T, dtype=np.float64)
    h = tensors["model.embed_tokens.weight"][np.asarray(ids)].astype(np.float32)
    mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        x = _rms(h, tensors[p + "input_layernorm.weight"], eps)
        q = (x @ tensors[p + "self_attn.q_proj.weight"].T).reshape(T, heads, hd)
        k = (x @ tensors[p + "self_attn.k_proj.weight"].T).reshape(T, heads, hd)
        v = (x @ tensors[p + "self_attn.v_proj.weight"].T).reshape(T, heads, hd)
        q, k = _rope(q, pos, theta), _rope(k, pos, theta)
        s = np.einsum("thd,uhd->htu", q, k) / np.sqrt(hd) + mask[None]
        s = s - s.max(-1, keepdims=True)
        w = np.exp(s)
        w /= w.sum(-1, keepdims=True)
        a = np.einsum("htu,uhd->thd", w, v).reshape(T, H)
        h = h + a @ tensors[p + "self_attn.o_proj.weight"].T
        x = _rms(h, tensors[p + "post_attention_layernorm.weight"], eps)
        g = x @ tensors[p + "mlp.gate_proj.weight"].T
        m = (g / (1.0 + np.exp(-g))) * (x @ tensors[p + "mlp.up_proj.weight"].T)
        h = h + m @ tensors[p + "mlp.down_proj.weight"].T
    out = [T - 1] if positions_out is None else positions_out
    x = _rms(h[out], tensors["model.norm.weight"], eps)
    return x @ tensors["lm_head.weight"].T


def greedy(config: dict, tensors: dict, ids: list[int], n_new: int) -> list[int]:
    """Greedy continuation, recomputing the whole context at each step (slow, simple, no cache to get wrong)."""
    seq = list(ids)
    for _ in range(n_new):
        seq.append(int(forward(config, tensors, seq)[0].argmax()))
    return seq[len(ids):]
