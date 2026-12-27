"""A fifth instrument, for sliding-window attention: ``window``, in the OLMo 3 architecture.

In such a model some layers may only look back a fixed number of positions. The instrument is a shift register like the
mirror, but each of its three layers aims a little further back than a window of 32 lets it see. A head's score rises
with every step up to its aim, so a head always reads the oldest position it can see, up to the aim. A windowed layer
therefore moves tokens by window - 1 places and a full layer by its aim, and the sum of the three moves is the distance
at which the reply reads the prompt back. The aims are chosen so that every combination of windowed and full layers,
with a window one too small, right or one too large, gives a different sum: the reply says which layers had a window
and how wide it was.

The construction and its arithmetic are written out in docs/instruments.md. refolmo.py is the independent forward pass.
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np

from .instruments import BETA, CONTEXT, NORM_EPS, Instrument, mirror_expect, readback

SLIDING, FULL = "sliding_attention", "full_attention"      # Hugging Face's names for the two kinds of layer
WINDOW = 32                                # a windowed layer sees its own position and the 31 before it
LAYERS = ((SLIDING, 7), (FULL, 13), (SLIDING, 10))         # kind of layer, and how far its aim lies beyond the window's edge
BITS = 18                                  # code bits of a token; enough for 262,144 tokens
CONSTANTS, BALANCE = 6, 2                  # stream entries that are always 1, and entries that make the norms exact
SLOTS = len(LAYERS) + 1                    # one for the token a position starts with, one for what each layer read
HIDDEN = CONSTANTS + BALANCE + SLOTS * BITS                # 80
PAIRS = HIDDEN // 2                        # one head as wide as the stream: 40 rotary pairs
ROPE_BASE = 500000.0                       # OLMo 3's own; a loader that ignores the field falls back to the same value
SCORE = 2500.0                             # attention score at the aim
SHARES = {0: 11, 1: 22, 2: 15, 3: 47, 5: 38, 9: 867}       # rotary pair -> its share of the score, in thousandths


# ---- where a head looks ------------------------------------------------------------------------------------------

def profile(distances) -> np.ndarray:
    """Score, as a fraction of SCORE, of a position this many steps from a head's aim, on either side of it. In plain floats
    with exact sums: numpy's own cosines and matrix products differ in the last bit from one processor to the next, and
    the margin made from these numbers is written into the model file."""
    waves = [(share / 1000, ROPE_BASE ** (-pair / PAIRS)) for pair, share in SHARES.items()]
    return np.array([math.fsum(share * math.cos(d * theta) for share, theta in waves) for d in np.asarray(distances).tolist()])


def pointer_margin(aim: int, context: int = CONTEXT) -> float:
    """By how much, in attention-score units, a head with this aim prefers the position it should read.

    Two things are needed. Every step from the position itself towards the aim must raise the score by at least this
    much: then the oldest visible position wins wherever the window or the start of the prompt cuts the view short.
    And the aim itself must beat every older position by as much, for layers that see all of the context.
    """
    f = profile(np.arange(context + 1))
    return float(SCORE * min((f[:aim] - f[1:aim + 1]).min(), (f[0] - f[aim + 1:]).min()))


# ---- what the instrument must do, also with a wrong window ---------------------------------------------------------

def reach(aim: int, kind: str, window: int) -> int:
    """How far back a layer reads: to its aim, or to the last position its window shows."""
    return min(aim, window - 1) if kind == SLIDING else aim


def delay(aims, kinds, window: int) -> int:
    return sum(reach(a, k, window) for a, k in zip(aims, kinds))


def signatures(meta: dict) -> dict[int, tuple[tuple, int]]:
    """Every delay that a wrong choice of windowed layers, or a window off by one, can give -> (kinds, window)."""
    aims, w, out = meta["aims"], meta["window"], {}
    for kinds in itertools.product((SLIDING, FULL), repeat=len(aims)):
        for size in ((w,) if SLIDING not in kinds else (w - 1, w, w + 1)):
            d = delay(aims, kinds, size)
            if d in out:
                raise ValueError(f"two faults share the delay {d}: {out[d]} and {(kinds, size)}")
            out[d] = (kinds, size)
    return out


def faults(meta: dict) -> dict[str, tuple[tuple, int]]:
    """The faults with a name -> (kinds, window) of the model an engine with that fault computes."""
    kinds, w = tuple(meta["layer_types"]), meta["window"]
    other = {SLIDING: FULL, FULL: SLIDING}
    return {"a window one too small": (kinds, w - 1), "a window one too large": (kinds, w + 1),
            "no window at all": ((FULL,) * len(kinds), w), "a window on every layer": ((SLIDING,) * len(kinds), w),
            "the window on the wrong layers": (tuple(other[k] for k in kinds), w)}


def expect(meta: dict, prompt: list[int], n_new: int, cycle: dict, *, kinds=None, window: int | None = None) -> list[int]:
    """The tokens the instrument writes after `prompt`; with `kinds` or `window`, what a model with those would write."""
    d = delay(meta["aims"], kinds or meta["layer_types"], window or meta["window"])
    return mirror_expect(prompt, n_new, d + 1, cycle)


def expect_short(meta: dict, prompt: list[int], n_new: int, cycle: dict, *, first: int, oldest: int) -> list[int]:
    """What the instrument writes when positions from `first` on are worked out on top of a kept state whose windowed layers
    hold nothing before position `oldest`. A head then reads the oldest position that is left of those it should see. What
    the full layer holds, and all that was worked out before the state was kept, is right."""
    layers = list(zip(meta["aims"], meta["layer_types"]))

    def source(t: int) -> int:
        """The position whose token ends up at position t: from the last layer down, each layer moves it further back."""
        for aim, kind in reversed(layers):
            seen = max(t - reach(aim, kind, meta["window"]), 0)
            t = max(seen, min(oldest, first)) if kind == SLIDING and t >= first else seen
        return t

    seq = list(prompt)
    for _ in range(n_new):
        seq.append(readback(cycle, seq[source(len(seq) - 1)]))
    return seq[len(prompt):]


def explain_kept(meta: dict, prompt: list[int], reply: list[int], cycle: dict, *, reused: int, held: int) -> str:
    """What is wrong with a reply to a prompt whose first `reused` tokens came from a kept state of `held` tokens. One fault
    is told apart from all others: the state kept only the cells that its own last position sees, the last `window`, although
    the prompt parts from it earlier."""
    want, size = expect(meta, prompt, len(reply), cycle), meta["window"]
    if reused and reply and list(reply) == expect_short(meta, prompt, len(reply), cycle, first=reused, oldest=max(held - size, 0)) != want:
        wrong = [i for i, (a, b) in enumerate(zip(want, reply)) if a != b]
        return (f"{len(wrong)} of {len(reply)} tokens wrong, the first at {wrong[0]}: exactly the reply from a state of {held} tokens "
                f"that holds only the last {size} cells of the windowed layers, with {reused} tokens reused")
    return "not what a state without its older windowed cells gives: " + explain(meta, prompt, reply, cycle)


def explain(meta: dict, prompt: list[int], reply: list[int], cycle: dict) -> str:
    """What a reply says about the windows an engine used. For showing what went wrong, not for the verdict."""
    names = {v: k for k, v in faults(meta).items()}
    for d, (kinds, size) in signatures(meta).items():
        if reply and mirror_expect(prompt, len(reply), d + 1, cycle) == list(reply):
            if d == meta["delay"]:
                return f"as designed: read {d} places back"
            shown = "".join("w" if k == SLIDING else "f" for k in kinds)
            return f"read {d} places back, not {meta['delay']}: {names.get((kinds, size), 'other windows')} (layers {shown}, window {size})"
    want = expect(meta, prompt, len(reply), cycle)
    i = next((i for i, (a, b) in enumerate(zip(want, reply)) if a != b), len(reply))
    if i == len(reply):
        return "an empty reply" if not reply else "as designed"
    seen, at = list(prompt) + list(reply[:i]), len(prompt) + i - 1          # the token was read from position `at`
    where = next((at - s for s, t in enumerate(seen) if readback(cycle, t) == reply[i]), None)     # in the prompt, not in its copy
    return (f"right for {i} tokens, then token {i} was read {where} places back, not {min(meta['delay'], at)}"
            if where is not None else f"right for {i} tokens, then token {i} is one that stands nowhere before it")


# ---- the weights ---------------------------------------------------------------------------------------------------

def codes(vocab: int) -> np.ndarray:
    if vocab > 1 << BITS:
        raise ValueError(f"a vocabulary of {vocab} tokens does not fit in {BITS} code bits")
    return np.where((np.arange(vocab)[:, None] >> np.arange(BITS)[None, :]) & 1, 1.0, -1.0).astype(np.float32)


def slot(i: int) -> slice:
    start = CONSTANTS + BALANCE + i * BITS
    return slice(start, start + BITS)


def build_window(vocab: int, cycle: dict[int, int], *, bos, eos, pad) -> Instrument:
    """Layer i reads slot i of the stream at the oldest position it can see, up to its aim, and writes it to slot i + 1.

    OLMo 3 has no norm in front of its attention and MLP, but one behind each, and one on the queries and on the keys,
    each over the full width. All of them are made exact: queries and keys are all ones before their norm, the output of
    each attention has 20 entries of +1 or -1 among 80, so its root mean square is exactly 1/2, and after the last layer
    all 80 entries of the stream are +1 or -1.
    """
    kinds, aims = [k for k, _ in LAYERS], [WINDOW - 1 + b for _, b in LAYERS]
    margin = min(pointer_margin(a) for a in aims)
    if margin < 30:
        raise ValueError(f"the heads prefer the wanted position by only {margin:.1f}")
    code, z = codes(vocab), lambda *s: np.zeros(s, np.float32)
    bal = range(CONSTANTS, CONSTANTS + BALANCE)
    pairs = np.array(list(SHARES))
    theta = ROPE_BASE ** (-pairs / PAIRS)
    amp = np.sqrt(SCORE * math.sqrt(HIDDEN) * np.array(list(SHARES.values())) / 1000)

    t: dict[str, np.ndarray] = {}
    emb = z(vocab, HIDDEN)
    emb[:, :CONSTANTS] = 1.0
    emb[:, slot(0)] = code
    t["model.embed_tokens.weight"] = emb
    for i, aim in enumerate(aims):
        p = f"model.layers.{i}."
        q, k, v, o, qn, kn = z(HIDDEN, HIDDEN), z(HIDDEN, HIDDEN), z(HIDDEN, HIDDEN), z(HIDDEN, HIDDEN), z(HIDDEN), z(HIDDEN)
        q[:, 0] = k[:, 0] = 1.0                                    # all ones, whatever the token; the norm keeps them
        qn[pairs] = amp                                            # the norms' gains then set the query and the key
        kn[pairs], kn[pairs + PAIRS] = amp * np.cos(theta * aim), amp * np.sin(theta * aim)
        v[np.arange(BITS), np.arange(HIDDEN)[slot(i)]] = 1.0
        o[np.arange(HIDDEN)[slot(i + 1)], np.arange(BITS)] = 1.0
        for j, b in enumerate(bal):                                # 0 -> 1 -> 0 -> 1
            v[BITS + j, 0] = 1.0
            o[b, BITS + j] = 1.0 if i % 2 == 0 else -1.0
        for n, a in (("q_proj", q), ("k_proj", k), ("v_proj", v), ("o_proj", o), ("q_norm", qn), ("k_norm", kn)):
            t[p + f"self_attn.{n}.weight"] = a
        t[p + "post_attention_layernorm.weight"] = np.full(HIDDEN, math.sqrt((BITS + BALANCE) / HIDDEN), np.float32)
        t[p + "mlp.gate_proj.weight"], t[p + "mlp.up_proj.weight"], t[p + "mlp.down_proj.weight"] = z(8, HIDDEN), z(8, HIDDEN), z(HIDDEN, 8)
        t[p + "post_feedforward_layernorm.weight"] = np.ones(HIDDEN, np.float32)
    t["model.norm.weight"] = np.ones(HIDDEN, np.float32)
    names = np.arange(vocab)
    for src, dst in cycle.items():
        names[src] = dst
    if len(set(names.tolist())) != vocab:
        raise ValueError("the read-back map is not a permutation of the vocabulary")
    head = z(vocab, HIDDEN)
    head[names, slot(len(aims))] = BETA * code
    t["lm_head.weight"] = head

    cfg = {"architectures": ["Olmo3ForCausalLM"], "model_type": "olmo3", "vocab_size": int(vocab), "hidden_size": HIDDEN,
           "intermediate_size": 8, "num_hidden_layers": len(aims), "num_attention_heads": 1, "num_key_value_heads": 1,
           "hidden_act": "silu", "max_position_embeddings": CONTEXT, "rms_norm_eps": NORM_EPS, "rope_theta": ROPE_BASE,
           "sliding_window": WINDOW, "layer_types": kinds, "tie_word_embeddings": False, "attention_bias": False,
           "attention_dropout": 0.0, "initializer_range": 0.02, "use_cache": True, "torch_dtype": "float32",
           "bos_token_id": bos, "eos_token_id": eos, "pad_token_id": pad}
    d = delay(aims, kinds, WINDOW)
    meta = {"window": WINDOW, "layer_types": kinds, "aims": aims, "delay": d, "period": d + 1, "bits": BITS, "context": CONTEXT,
            "cycle": {str(a): int(b) for a, b in cycle.items()}, "pointer_margin": margin, "output_margin": 2 * BETA}
    signatures(meta)                                               # refuses aims that would leave two faults looking alike
    return Instrument("window", cfg, t, meta)


# ---- the model file ------------------------------------------------------------------------------------------------

def gguf_name(name: str) -> str:
    whole = {"model.embed_tokens.weight": "token_embd.weight", "lm_head.weight": "output.weight", "model.norm.weight": "output_norm.weight"}
    if name in whole:
        return whole[name]
    _, _, blk, rest = name.split(".", 3)
    part = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
            "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm", "post_attention_layernorm": "post_attention_norm",
            "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down", "post_feedforward_layernorm": "post_ffw_norm"}
    return f"blk.{blk}.{part[rest.removesuffix('.weight')]}.weight"


def write_gguf(inst: Instrument, fam, path: str, name: str, extra_meta: dict | None = None) -> None:
    """The file llama.cpp's converter writes for an Olmo3ForCausalLM folder. This architecture's rotary pairs are laid out
    as in Hugging Face's, so no matrix is permuted. The tokenizer fields are those of ggufio.write_gguf,
    but for add_space_prefix, which the converter writes for Llama only."""
    import gguf

    from .ggufio import add_tokenizer

    cfg = inst.config
    w = gguf.GGUFWriter(path, "olmo2")                     # llama.cpp's name for OLMo 2 and 3
    w.add_type("model")
    w.add_name(name)
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg["num_key_value_heads"])
    w.add_rope_freq_base(cfg["rope_theta"])
    w.add_rope_freq_base_swa(cfg["rope_theta"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_file_type(0)
    w.add_sliding_window(cfg["sliding_window"])
    w.add_sliding_window_pattern([k == SLIDING for k in cfg["layer_types"]])
    w.add_quantization_version(2)

    add_tokenizer(w, fam, cfg, space_prefix=False)

    w.add_string("testnzort.kind", inst.kind)
    w.add_string("testnzort.weights_sha256", inst.digest())
    w.add_string("testnzort.meta", json.dumps({**inst.meta, **(extra_meta or {})}, sort_keys=True))
    for hf_name in sorted(inst.tensors):
        w.add_tensor(gguf_name(hf_name), np.ascontiguousarray(inst.tensors[hf_name], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
