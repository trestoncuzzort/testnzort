"""A hand-built known-answer model with state outside the attention cache, in the LFM2 architecture.

LFM2 mixes two kinds of block: attention, and a gated causal convolution that looks at the last three positions. An
engine keeps the convolution's last two inputs per sequence, in a memory of their own beside the attention cache, and
has to save, restore, copy and clear them with everything else. The other instruments have no such state.

``hybrid``   A shift register like the actor: 16 blocks, ten convolutions and six attention blocks in the order of the
             published LFM2.5-1.2B, that together carry a token 255 places. Token u of the context, once the prompt has
             ended, is the read-back of token u - 256. Where there is no such token it is one fixed token, the blank.

See docs/drafts/hybrid.md for the construction and its arithmetic.
"""
from __future__ import annotations

import json
import math

import numpy as np

from . import instruments as I
from .instruments import CONTEXT, HEAD_DIM, HEADS, HIDDEN, NORM_EPS, PAIRS, ROPE_BASE, SCORE, USED_PAIRS, Instrument

L_CACHE = 3            # width of the convolution, as in LFM2.5-1.2B; the state is the last 2 inputs
BETA = 40.0            # output logit per matching code bit
BLANK = 40.0           # what the blank token gets from a constant; every lead is at least 2 * BETA - BLANK = 40

# (kind, how many places back). The kinds are those of LFM2.5-1.2B, block by block; the offsets add up to 255. An
# attention offset may be at most the sum of the offsets before it (see build_hybrid).
LAYERS = (("conv", 2), ("conv", 1), ("attention", 3), ("conv", 2), ("conv", 1), ("attention", 9), ("conv", 2), ("conv", 1),
          ("attention", 21), ("conv", 2), ("attention", 44), ("conv", 1), ("attention", 89), ("conv", 2), ("attention", 74),
          ("conv", 1))


def pointer_gain() -> float:
    """The gain of both the query norm and the key norm that makes the wanted position score SCORE.

    A query or key has the length of USED_PAIRS unit entries. RMS norm over HEAD_DIM entries scales it to the length
    sqrt(HEAD_DIM), so a matching pair scores gain^2 * HEAD_DIM / sqrt(HEAD_DIM).
    """
    return math.sqrt(SCORE / math.sqrt(HEAD_DIM))


def build_hybrid(vocab: int, cycle: dict[int, int], *, blank: int, bos, eos, pad, layers=LAYERS) -> Instrument:
    """A shift register whose first blocks are empty: after offsets that add up to D, position t carries token t - D,
    and nothing (all zeros) when t < D.

    A convolution block adds x(t - o) - x(t) to the carried entries; its state starts as zeros, so a position with
    nothing `o` places back becomes empty. An attention block does the same with two heads, as in build_register. A
    head whose target lies before the start looks at an unspecified mixture of positions 0..t. That is harmless when
    all of them are empty, which is so when t < o <= D: hence the limit on the offsets.
    """
    delay = 0
    for kind, o in layers:
        if kind not in ("conv", "attention") or o < 1 or (kind == "conv" and o >= L_CACHE) or (kind == "attention" and o > delay):
            raise ValueError(f"a {kind} block cannot look {o} places back after a delay of {delay}")
        delay += o
    if not delay:
        raise ValueError("a register needs at least one block")
    if blank in cycle or not 0 <= blank < vocab:
        raise ValueError("the blank must be an ordinary token that reads back as itself")
    bits = I.code_bits(vocab)
    carry = HIDDEN - bits
    codes = I.token_codes(vocab)
    theta = I.rope_theta()
    z = lambda *s: np.zeros(s, np.float32)
    ones = lambda n: np.ones(n, np.float32)

    emb = z(vocab, HIDDEN)
    emb[:, :carry] = 1.0
    emb[:, carry:] = codes
    t: dict[str, np.ndarray] = {"model.embed_tokens.weight": emb}
    for i, (kind, off) in enumerate(layers):
        p = f"model.layers.{i}."
        t[p + "operator_norm.weight"], t[p + "ffn_norm.weight"] = ones(HIDDEN), ones(HIDDEN)
        t[p + "feed_forward.w1.weight"], t[p + "feed_forward.w3.weight"], t[p + "feed_forward.w2.weight"] = z(8, HIDDEN), z(8, HIDDEN), z(HIDDEN, 8)
        r = np.arange(carry, HIDDEN)
        if kind == "conv":
            into, out, kernel = z(3 * HIDDEN, HIDDEN), z(HIDDEN, HIDDEN), z(HIDDEN, 1, L_CACHE)
            into[r, 0] = 1.0                               # the gate before the convolution: a constant 1
            into[HIDDEN + r, 0] = 1.0                      # the gate after it: a constant 1
            into[2 * HIDDEN + r, r] = 1.0                  # its input: the carried entries
            kernel[r, 0, L_CACHE - 1 - off] = 1.0          # the kernel runs from the oldest position to the newest
            kernel[r, 0, L_CACHE - 1] = -1.0
            out[r, r] = 1.0
            t[p + "conv.in_proj.weight"], t[p + "conv.conv.weight"], t[p + "conv.out_proj.weight"] = into, kernel, out
            continue
        wq, wk, wv, wo = (z(HIDDEN, HIDDEN) for _ in range(4))
        for head, target, gain in ((0, off, 1.0), (1, 0, -1.0)):
            base = head * HEAD_DIM
            for j in range(USED_PAIRS):
                wq[base + j, 0] = 1.0
                wk[base + j, 0] = math.cos(theta[j] * target)
                wk[base + j + PAIRS, 0] = math.sin(theta[j] * target)
            for b in range(bits):
                wv[base + b, carry + b] = 1.0
                wo[carry + b, base + b] = gain
        for n, w in (("q_proj", wq), ("k_proj", wk), ("v_proj", wv), ("out_proj", wo),
                     ("q_layernorm", ones(HEAD_DIM) * pointer_gain()), ("k_layernorm", ones(HEAD_DIM) * pointer_gain())):
            t[p + f"self_attn.{n}.weight"] = w.astype(np.float32)
    t["model.embedding_norm.weight"] = ones(HIDDEN)        # LFM2's name for the norm after the last block

    readback = np.arange(vocab)
    for src, dst in cycle.items():
        readback[src] = dst
    if len(set(readback.tolist())) != vocab:
        raise ValueError("the read-back map is not a permutation of the vocabulary")
    head_w = z(vocab, HIDDEN)
    head_w[readback, carry:] = BETA * codes
    head_w[blank, 0] = BLANK                               # an empty register gives every token 0 and the blank more
    t["lm_head.weight"] = head_w

    cfg = {"architectures": ["Lfm2ForCausalLM"], "model_type": "lfm2", "vocab_size": int(vocab), "hidden_size": HIDDEN,
           "intermediate_size": 8, "block_ff_dim": 8, "block_auto_adjust_ff_dim": False, "block_ffn_dim_multiplier": 1.0,
           "block_multiple_of": 8, "num_hidden_layers": len(layers), "num_attention_heads": HEADS, "num_key_value_heads": HEADS,
           "layer_types": ["conv" if k == "conv" else "full_attention" for k, _ in layers], "conv_L_cache": L_CACHE, "conv_bias": False,
           "max_position_embeddings": CONTEXT, "norm_eps": NORM_EPS, "rope_theta": ROPE_BASE, "tie_word_embeddings": False,
           "tie_embedding": False, "initializer_range": 0.02, "use_cache": True, "torch_dtype": "float32",
           "bos_token_id": bos, "eos_token_id": eos, "pad_token_id": pad}
    meta = {"layers": [[k, o] for k, o in layers], "delay": delay, "period": delay + 1, "bits": bits, "blank": int(blank),
            "cycle": {str(k): int(v) for k, v in cycle.items()}, "pointer_margin": I.pointer_margin(CONTEXT),
            "output_margin": 2 * BETA - BLANK, "context": CONTEXT}
    return Instrument("hybrid", cfg, t, meta)


# ---- what it must generate ---------------------------------------------------------------------------------------

def expect(prompt: list[int], n_new: int, meta: dict) -> list[int]:
    """The tokens generated after `prompt`: token u is the read-back of token u - period, or the blank."""
    period, blank, cycle = int(meta["period"]), int(meta["blank"]), meta["cycle"]
    seq = list(prompt)
    for u in range(len(prompt), len(prompt) + n_new):
        seq.append(I.readback(cycle, seq[u - period]) if u >= period else blank)
    return seq[len(prompt):]


def lost_state_shows(meta: dict, boundary: int) -> dict[int, int]:
    """If every convolution loses its state just before position `boundary`, which positions name a wrong token?

    Block i with offset o then gives positions boundary .. boundary + o - 1 an empty register instead of the right
    token, and the blocks after it carry that on by the sum R of their offsets. Returns {position: block}. A reply of m
    tokens to a prompt of n shows positions n - 1 .. n + m - 2.
    """
    out, rest = {}, int(meta["delay"])
    for i, (kind, o) in enumerate(meta["layers"]):
        rest -= o
        if kind == "conv":
            out.update({boundary + rest + j: i for j in range(o)})
    return out


def places_at_risk(meta: dict, boundary: int, n: int, m: int) -> list[int]:
    """Which tokens of a reply of m tokens to a prompt of n change if the state is lost, or is another prompt's, at
    `boundary`. An empty list means that such a fault stays inside the prompt and the reply cannot show it. Near the
    start of a sequence another prompt's state changes these and more (it fills registers that should be empty)."""
    return sorted(p - (n - 1) for p in lost_state_shows(meta, boundary) if 0 <= p - (n - 1) < m)


def pick_blank(fam, glyphs) -> int:
    """A character that tokenizes alone and has no other job."""
    from .tok import pick_glyphs
    used = (*glyphs.emit.values(), *glyphs.shown.values(), glyphs.fill, glyphs.sep)
    return pick_glyphs(fam, 1, exclude=used)[0]


# ---- the model file ----------------------------------------------------------------------------------------------

_NAMES = {"model.embed_tokens.weight": "token_embd.weight", "lm_head.weight": "output.weight",
          "model.embedding_norm.weight": "token_embd_norm.weight"}
_BLOCK_NAMES = {"operator_norm": "attn_norm", "ffn_norm": "ffn_norm", "feed_forward.w1": "ffn_gate", "feed_forward.w2": "ffn_down",
                "feed_forward.w3": "ffn_up", "conv.conv": "shortconv.conv", "conv.in_proj": "shortconv.in_proj",
                "conv.out_proj": "shortconv.out_proj", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
                "self_attn.v_proj": "attn_v", "self_attn.out_proj": "attn_output", "self_attn.q_layernorm": "attn_q_norm",
                "self_attn.k_layernorm": "attn_k_norm"}


def gguf_name(name: str) -> str:
    if name in _NAMES:
        return _NAMES[name]
    _, _, blk, rest = name.split(".", 3)
    return f"blk.{blk}.{_BLOCK_NAMES[rest.removesuffix('.weight')]}.weight"


def write_gguf(inst: Instrument, fam, path: str, name: str, extra_meta: dict | None = None) -> None:
    """The LFM2 counterpart of ggufio.write_gguf. A block is a convolution when its number of key/value heads is 0."""
    import gguf

    from .ggufio import _has_nfc, _pair_template, vocab_fields

    cfg = inst.config
    w = gguf.GGUFWriter(path, "lfm2")
    w.add_type("model")
    w.add_name(name)
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["block_ff_dim"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv([0 if k == "conv" else cfg["num_key_value_heads"] for k in cfg["layer_types"]])
    w.add_rope_freq_base(cfg["rope_theta"])
    w.add_layer_norm_rms_eps(cfg["norm_eps"])
    w.add_file_type(0)                                    # all tensors float32
    w.add_vocab_size(cfg["vocab_size"])
    w.add_shortconv_l_cache(cfg["conv_L_cache"])
    w.add_quantization_version(2)

    tokens, types, merges = vocab_fields(fam)              # from here to the metadata: as in ggufio.write_gguf
    if fam.config.get("add_prefix_space") is not None:
        w.add_bool("tokenizer.ggml.add_space_prefix", bool(fam.config["add_prefix_space"]))
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(fam.gguf_pre)
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_eos_token_id(cfg["eos_token_id"])
    w.add_pad_token_id(cfg["pad_token_id"])
    w.add_bos_token_id(cfg["bos_token_id"])
    for field_name, token_id in fam.special_ids().items():
        w.add_uint32(f"tokenizer.ggml.{field_name}_token_id", token_id)
    w.add_add_bos_token(bool(fam.config.get("add_bos_token", False)))
    w.add_add_eos_token(bool(fam.config.get("add_eos_token", False)))
    if _pair_template(fam.raw.get("post_processor")):
        w.add_bool("tokenizer.ggml.add_sep_token", False)
    if fam.chat_template:
        w.add_chat_template(fam.chat_template)
    if _has_nfc(fam.raw.get("normalizer")):
        w.add_bool("tokenizer.ggml.normalizer.nfc", True)
    if "clean_up_tokenization_spaces" in fam.config:
        w.add_bool("tokenizer.ggml.clean_spaces", bool(fam.config["clean_up_tokenization_spaces"]))

    w.add_string("testnzort.kind", inst.kind)
    w.add_string("testnzort.weights_sha256", inst.digest())
    w.add_string("testnzort.meta", json.dumps({**inst.meta, **(extra_meta or {})}, sort_keys=True))
    for hf_name in sorted(inst.tensors):
        a = np.ascontiguousarray(inst.tensors[hf_name], dtype=np.float32)
        w.add_tensor(gguf_name(hf_name), a.squeeze(1) if a.ndim == 3 else a)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
