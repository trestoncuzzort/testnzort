"""The numpy forward pass for models with a mixture-of-experts layer, beside `refmodel.py`, which it leaves as it is.

It follows the published definition of Mixtral: "Mixtral of Experts" (arXiv 2401.04088), section 2.1, and Hugging Face
transformers' `MixtralSparseMoeBlock` (v4.57.1): softmax over all experts, the k largest, divided by their sum, each
expert a SiLU-gated MLP `w2(silu(w1 x) * w3 x)`. It works token by token, which is slow and leaves nothing to group or
scatter wrongly. Equal scores are resolved in favour of the earlier expert; the definition does not say.
"""
from __future__ import annotations

import numpy as np

from .refmodel import _rms, _rope


def route(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(chosen experts, their weights) for one token, in 32-bit floats."""
    p = np.exp(scores - scores.max())
    p /= p.sum()
    chosen = np.argsort(-p, kind="stable")[:k]
    return chosen, p[chosen] / p[chosen].sum()


def moe_block(x: np.ndarray, tensors: dict, prefix: str, k: int) -> np.ndarray:
    """x: (tokens, hidden), already normed. Returns what the block adds to the stream."""
    out = np.zeros_like(x)
    scores = x @ tensors[prefix + "gate.weight"].T
    for t in range(len(x)):
        for e, w in zip(*route(scores[t], k)):
            w1, w2, w3 = (tensors[f"{prefix}experts.{e}.{n}.weight"] for n in ("w1", "w2", "w3"))
            g = w1 @ x[t]
            out[t] += w * (w2 @ (g / (1.0 + np.exp(-g)) * (w3 @ x[t])))
    return out


def forward(config: dict, tensors: dict, ids: list[int], positions_out: list[int] | None = None) -> np.ndarray:
    """Logits (len(positions_out), vocab) for the given token ids. positions_out defaults to the last position only."""
    T, H, heads = len(ids), config["hidden_size"], config["num_attention_heads"]
    hd, eps, k = H // heads, config["rms_norm_eps"], config["num_experts_per_tok"]
    theta = config["rope_theta"] ** (-np.arange(hd // 2, dtype=np.float64) / (hd // 2))
    pos = np.arange(T, dtype=np.float64)
    h = tensors["model.embed_tokens.weight"][np.asarray(ids)].astype(np.float32)
    mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        x = _rms(h, tensors[p + "input_layernorm.weight"], eps)
        q, key, v = ((x @ tensors[p + f"self_attn.{n}_proj.weight"].T).reshape(T, heads, hd) for n in ("q", "k", "v"))
        s = np.einsum("thd,uhd->htu", _rope(q, pos, theta), _rope(key, pos, theta)) / np.float32(np.sqrt(hd)) + mask[None]
        w = np.exp(s - s.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        h = h + np.einsum("htu,uhd->thd", w, v).reshape(T, H) @ tensors[p + "self_attn.o_proj.weight"].T
        h = h + moe_block(_rms(h, tensors[p + "post_attention_layernorm.weight"], eps), tensors, p + "block_sparse_moe.", k)
    out = [T - 1] if positions_out is None else positions_out
    return _rms(h[out], tensors["model.norm.weight"], eps) @ tensors["lm_head.weight"].T
