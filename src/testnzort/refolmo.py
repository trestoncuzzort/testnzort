"""A small, plain numpy implementation of the OLMo 3 forward pass, beside refmodel.py for Llama.

It follows Hugging Face's definition (transformers, models/olmo3/modeling_olmo3.py): no norm in front of the attention or
the MLP, an RMS norm behind each before it is added to the stream, an RMS norm on all queries and on all keys of a
position before they are split into heads, rotary positions on half-split pairs, a SiLU-gated MLP. A layer of the kind
"sliding_attention" sees position s from position t when t - sliding_window < s <= t, any other layer when s <= t.
It knows nothing of how the instrument is built.
"""
from __future__ import annotations

import numpy as np


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(eps)) * w


def _rope(x, theta):
    """x: (T, heads, head_dim). Rotate each (i, i + head_dim/2) pair by position * theta[i]."""
    half = x.shape[-1] // 2
    ang = np.arange(len(x), dtype=np.float64)[:, None] * theta[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1).astype(np.float32)


def visible(T: int, window: int | None) -> np.ndarray:
    """visible[t, s]: may position t look at position s?"""
    back = np.arange(T)[:, None] - np.arange(T)[None, :]
    return (back >= 0) & (back < window) if window else back >= 0


def forward(config: dict, tensors: dict, ids: list[int], positions_out: list[int] | None = None, lost: tuple[int, int] | None = None) -> np.ndarray:
    """Logits (len(positions_out), vocab) for the given token ids. positions_out defaults to the last position only.
    `lost` = (first, oldest) hides from the positions `first` and later, in the sliding layers, all before `oldest`: an
    engine that goes on from a kept state in which those cells are missing."""
    T, H, heads, eps = len(ids), config["hidden_size"], config["num_attention_heads"], config["rms_norm_eps"]
    if config["num_key_value_heads"] != heads:
        raise ValueError("grouped queries are not implemented")
    hd = H // heads
    theta = config["rope_theta"] ** (-np.arange(hd // 2, dtype=np.float64) / (hd // 2))
    h = tensors["model.embed_tokens.weight"][np.asarray(ids)].astype(np.float32)
    for i, kind in enumerate(config["layer_types"]):
        w = {k: tensors[f"model.layers.{i}.{k}.weight"] for k in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm",
            "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "post_feedforward_layernorm")}
        q = _rms(h @ w["self_attn.q_proj"].T, w["self_attn.q_norm"], eps).reshape(T, heads, hd)
        k = _rms(h @ w["self_attn.k_proj"].T, w["self_attn.k_norm"], eps).reshape(T, heads, hd)
        v = (h @ w["self_attn.v_proj"].T).reshape(T, heads, hd)
        s = np.einsum("thd,uhd->htu", _rope(q, theta), _rope(k, theta)) / np.float32(np.sqrt(hd))
        may = visible(T, config["sliding_window"] if kind == "sliding_attention" else None)
        if lost and kind == "sliding_attention":
            may[lost[0]:, :min(lost)] = False
        s = np.where(may[None], s, -np.inf)
        a = np.exp(s - s.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        out = np.einsum("htu,uhd->thd", a, v).reshape(T, H) @ w["self_attn.o_proj"].T
        h = h + _rms(out, w["post_attention_layernorm"], eps)
        g = h @ w["mlp.gate_proj"].T
        out = ((g / (1.0 + np.exp(-g))) * (h @ w["mlp.up_proj"].T)) @ w["mlp.down_proj"].T
        h = h + _rms(out, w["post_feedforward_layernorm"], eps)
    x = _rms(h[[T - 1] if positions_out is None else positions_out], tensors["model.norm.weight"], eps)
    return x @ tensors["lm_head.weight"].T
