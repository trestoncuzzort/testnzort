"""Hand-built known-answer models ("instruments") in the plain Llama architecture.

Nothing here is trained. Every weight is set by hand, with numpy, so that the model computes a function chosen in
advance. The functions are simple on purpose: an inference engine that serves these files must reproduce them
exactly, and anything else is the engine's doing, not the model's.

Four instruments:

``dice``     The next-token distribution is one designed constant, whatever the context.
``walk``     The next-token distribution depends on the last token only: a dice with ten sides and ten laws.
``mirror``   A shift register made of layers that each look exactly one position back. After L layers the model
             names the token that stood L positions earlier (or the first token, when there are not L earlier
             ones). Generating after a prompt therefore reads the whole prompt back, from its first token.
``actor``    The same function from layers that look 1, 2, 4, ... positions back, so 8 layers do the work of 255
             and it is about thirty times faster. It says whatever the prompt carries at the right distance, which
             makes it a scripted model with no training.

See docs/instruments.md for the construction and its arithmetic.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from dataclasses import dataclass, field

import numpy as np

HIDDEN = 64            # residual width of the register models; every entry is +1 or -1, so RMS norm is the identity
HEADS = 2
HEAD_DIM = HIDDEN // HEADS
PAIRS = HEAD_DIM // 2  # rotary pairs per head
ROPE_BASE = 10000.0
USED_PAIRS = 6         # the six highest rotary frequencies carry the position pointer
SCORE = 500.0          # attention score at the wanted offset
BETA = 20.0            # output logit per matching code bit; the top-1 margin of a register model is 2 * BETA
CONTEXT = 8192         # positions the pointer arithmetic is checked for; written into the model as its context size
NORM_EPS = 1e-30       # every stream has a mean square of 1, and 1 + 1e-30 is 1 in 32-bit and 64-bit floats; engines
                       # of 2024 refuse an epsilon of 0
DICE_HIDDEN = 16
HEADS_FLAT = 1          # one head of width 16: PyTorch's attention kernels take no head narrower than that
WALK_GRID = 2.0 ** -10 # the walk's logits are multiples of this, which makes its sums exact in 32-bit floats
DICE_FLOOR = -40.0     # logit of every token that is not a face of the dice


def rope_theta(pairs: int = PAIRS, base: float = ROPE_BASE) -> np.ndarray:
    return base ** (-np.arange(pairs, dtype=np.float64) / pairs)


def pointer_profile(max_distance: int) -> np.ndarray:
    """Score, as a fraction of SCORE, that a pointer head gives a position `d` steps away from its target, d >= 1.

    A pointer head's score for a position at distance d from the one it wants is SCORE * mean_i cos(theta_i * d)
    over the used rotary pairs: 1 at the target, and this value everywhere else. In plain floats with exact sums, as in
    window.profile: the margin made from it is written into the model files, and numpy's cosines and means can differ in
    the last bit from one processor to the next.
    """
    theta = [ROPE_BASE ** (-j / PAIRS) for j in range(USED_PAIRS)]
    return np.array([math.fsum(math.cos(d * t) for t in theta) / USED_PAIRS for d in range(1, max_distance + 1)])


def pointer_margin(context: int = CONTEXT) -> float:
    """Smallest gap, in attention-score units, between the wanted position and any other position in the context."""
    return float(SCORE * (1.0 - pointer_profile(context).max()))


def code_bits(vocab: int) -> int:
    bits = max(1, math.ceil(math.log2(vocab)))
    if bits > HEAD_DIM:
        raise ValueError(f"vocabulary of {vocab} tokens needs {bits} code bits; this build supports up to {HEAD_DIM}")
    return bits


def token_codes(vocab: int) -> np.ndarray:
    """One row per token: its id written in binary with -1 for 0 and +1 for 1."""
    bits = code_bits(vocab)
    return np.where((np.arange(vocab)[:, None] >> np.arange(bits)[None, :]) & 1, 1.0, -1.0).astype(np.float32)


@dataclass
class Instrument:
    kind: str
    config: dict
    tensors: dict
    meta: dict = field(default_factory=dict)

    def digest(self) -> str:
        h = hashlib.sha256()
        for name in sorted(self.tensors):
            a = self.tensors[name]
            h.update(name.encode())
            h.update(str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def _config(vocab, hidden, layers, heads, bos, eos, pad, max_pos=CONTEXT):
    return {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": int(vocab), "hidden_size": hidden,
        "intermediate_size": 8, "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": heads,
        "head_dim": hidden // heads, "hidden_act": "silu", "max_position_embeddings": max_pos, "rms_norm_eps": NORM_EPS,
        "rope_theta": ROPE_BASE, "tie_word_embeddings": False, "attention_bias": False, "attention_dropout": 0.0,
        "mlp_bias": False, "initializer_range": 0.02, "use_cache": True, "torch_dtype": "float32",
        "bos_token_id": bos, "eos_token_id": eos, "pad_token_id": pad,
    }


def _blank_layers(tensors, layers, hidden, inter=8):
    z = lambda *s: np.zeros(s, np.float32)
    for i in range(layers):
        p = f"model.layers.{i}."
        for n in ("q", "k", "v", "o"):
            tensors[p + f"self_attn.{n}_proj.weight"] = z(hidden, hidden)
        tensors[p + "mlp.gate_proj.weight"] = z(inter, hidden)
        tensors[p + "mlp.up_proj.weight"] = z(inter, hidden)
        tensors[p + "mlp.down_proj.weight"] = z(hidden, inter)
        tensors[p + "input_layernorm.weight"] = np.ones(hidden, np.float32)
        tensors[p + "post_attention_layernorm.weight"] = np.ones(hidden, np.float32)
    tensors["model.norm.weight"] = np.ones(hidden, np.float32)


def build_dice(vocab: int, faces: dict[int, float], *, bos, eos, pad, floor: float = DICE_FLOOR) -> Instrument:
    """A model whose next-token logits are log(faces[token]) for the faces and `floor` for every other token.

    Token embeddings are all-ones, the single block is all-zero, RMS norm of all-ones is all-ones, and the
    output matrix holds the designed logits in column 0. So logits[i] equals the stored float32 value bit for bit,
    in any order of summation.
    """
    if abs(sum(faces.values()) - 1.0) > 1e-9:
        raise ValueError("face probabilities must sum to 1")
    h = DICE_HIDDEN
    t: dict[str, np.ndarray] = {}
    t["model.embed_tokens.weight"] = np.ones((vocab, h), np.float32)
    _blank_layers(t, 1, h)
    head = np.zeros((vocab, h), np.float32)
    head[:, 0] = floor
    for tok, p in faces.items():
        head[tok, 0] = math.log(p)
    t["lm_head.weight"] = head
    cfg = _config(vocab, h, 1, HEADS_FLAT, bos, eos, pad)
    meta = {"faces": {str(k): v for k, v in faces.items()}, "floor": floor,
            "logits": {str(k): float(head[k, 0]) for k in faces}}
    return Instrument("dice", cfg, t, meta)


def hadamard(n: int) -> np.ndarray:
    """Sylvester's matrix: n rows of +1 and -1, any two of them orthogonal. n is a power of two."""
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def build_walk(vocab: int, faces: dict[int, float], *, bos, eos, pad, floor: float = DICE_FLOOR, step: int = 3) -> Instrument:
    """A dice with a memory of one token. After face c the law is the dice's own, moved round by `step` * c places;
    after any token that is not a face it is the dice's own.

    A token's embedding is one row of a Hadamard matrix, chosen by its class (the face it is, or "other"), so every
    entry is +1 or -1 and RMS norm changes nothing. The output matrix is L H / 16, with L[token, class] the designed
    logit, and H H^T = 16 I gives logits = L[:, class]. The designed logits are rounded to multiples of 2^-10, so each
    term of the sum is a multiple of 2^-14 below 40 in size and the sum is exact in 32-bit floats in any order.
    """
    toks, probs = list(faces), list(faces.values())
    k, h = len(toks), DICE_HIDDEN
    if k + 1 > h or math.gcd(step, k) != 1:
        raise ValueError("too many faces, or a step that does not give every face its own law")
    H = hadamard(h)
    logit = [round(math.log(p) / WALK_GRID) * WALK_GRID for p in probs]
    law = np.full((vocab, h), floor, np.float32)           # designed logit of each token after each class
    for c in range(h):
        shift = step * c if c < k else 0
        for i, tok in enumerate(toks):
            law[tok, c] = logit[(i - shift) % k]
    cls = np.full(vocab, k)
    cls[toks] = np.arange(k)
    t: dict[str, np.ndarray] = {"model.embed_tokens.weight": H[cls].astype(np.float32)}
    _blank_layers(t, 1, h)
    t["lm_head.weight"] = (law.astype(np.float64) @ H / h).astype(np.float32)
    cfg = _config(vocab, h, 1, HEADS_FLAT, bos, eos, pad)
    meta = {"faces": {str(k_): v for k_, v in faces.items()}, "floor": floor, "step": step, "logits": logit}
    return Instrument("walk", cfg, t, meta)


def walk_logits(meta: dict, last: int | None) -> list[float]:
    """The designed logits of the faces, in face order, after face number `last` (None: after any other token)."""
    base, k = meta["logits"], len(meta["logits"])
    return [base[(i - meta["step"] * last) % k] if last is not None else base[i] for i in range(k)]


def glyph_cycle(special: list[int], glyphs_a: list[int], glyphs_b: list[int]) -> dict[int, int]:
    """The read-back map of a register model, as a permutation of token ids.

    special token s  -> stand-in A(s): a special token in the context is read back as a harmless character;
    stand-in A(s)    -> stand-in B(s);
    stand-in B(s)    -> s: writing B(s) in a prompt makes the model emit the real special token.
    Every other token reads back as itself.
    """
    if len(glyphs_a) < len(special) or len(glyphs_b) < len(special):
        raise ValueError("not enough stand-in characters for the special tokens")
    n = len(special)
    if len({*special, *glyphs_a[:n], *glyphs_b[:n]}) != 3 * n:
        raise ValueError("the special tokens and their two sets of stand-ins must all be different")
    out = {}
    for s, a, b in zip(special, glyphs_a, glyphs_b):
        out[s], out[a], out[b] = a, b, s
    return out


def build_register(vocab: int, offsets: list[int], cycle: dict[int, int], *, bos, eos, pad, kind: str) -> Instrument:
    """A shift register: layer i replaces the carried token at position t by the one carried at t - offsets[i].

    Stream of a position = [constants | code of the carried token]. The embedding sets the carried token to the
    position's own token. Head 0 of each layer points `offset` positions back and adds that position's carried
    code; head 1 points at the position itself and subtracts its own carried code. Queries and keys are built from
    one constant and the rotary position code only, so where a head looks never depends on the text.

    A position closer to the start than `offset` has nothing to look back to. Because each offset is at most one more
    than the sum of the offsets before it, every position such a head can see carries the first token at that moment,
    so whatever it averages is the first token again: after all layers position t carries token max(t - delay, 0).
    """
    if not offsets or any(o < 1 or o > 1 + sum(offsets[:i]) for i, o in enumerate(offsets)):
        raise ValueError(f"offsets {offsets[:8]} leave early positions without a defined token")
    bits = code_bits(vocab)
    nc = HIDDEN - bits
    carry = nc
    codes = token_codes(vocab)
    theta = rope_theta()
    amp = math.sqrt(SCORE * math.sqrt(HEAD_DIM) / USED_PAIRS)
    margin = pointer_margin(CONTEXT)

    t: dict[str, np.ndarray] = {}
    emb = np.zeros((vocab, HIDDEN), np.float32)
    emb[:, :nc] = 1.0
    emb[:, carry:] = codes
    t["model.embed_tokens.weight"] = emb
    _blank_layers(t, len(offsets), HIDDEN)
    for i, off in enumerate(offsets):
        p = f"model.layers.{i}.self_attn."
        wq, wk, wv, wo = (t[p + f"{n}_proj.weight"] for n in ("q", "k", "v", "o"))
        for head, target, gain in ((0, off, 1.0), (1, 0, -1.0)):
            base = head * HEAD_DIM
            for j in range(USED_PAIRS):
                wq[base + j, 0] = amp
                wk[base + j, 0] = amp * math.cos(theta[j] * target)
                wk[base + j + PAIRS, 0] = amp * math.sin(theta[j] * target)
            for r in range(bits):
                wv[base + r, carry + r] = 1.0
                wo[carry + r, base + r] = gain
    head_w = np.zeros((vocab, HIDDEN), np.float32)
    readback = np.arange(vocab)
    for src, dst in cycle.items():
        readback[src] = dst
    if len(set(readback.tolist())) != vocab:
        raise ValueError("the read-back map is not a permutation of the vocabulary")
    head_w[readback, carry:] = BETA * codes                # token readback[x] is emitted when the carry holds x
    t["lm_head.weight"] = head_w
    cfg = _config(vocab, HIDDEN, len(offsets), HEADS, bos, eos, pad)
    meta = {"offsets": offsets, "delay": int(sum(offsets)), "period": int(sum(offsets)) + 1, "bits": bits,
            "cycle": {str(k): int(v) for k, v in cycle.items()}, "pointer_margin": margin, "output_margin": 2 * BETA,
            "context": CONTEXT}
    return Instrument(kind, cfg, t, meta)


def build_mirror(vocab, cycle, *, period: int = 256, **ids) -> Instrument:
    """Unit shifts only: period - 1 layers."""
    if period < 2:
        raise ValueError("a mirror needs a period of at least 2")
    return build_register(vocab, [1] * (period - 1), cycle, kind="mirror", **ids)


def build_actor(vocab, cycle, *, period: int = 256, **ids) -> Instrument:
    """The same function from doubling shifts: log2(period) layers."""
    k = int(math.log2(period)) if period > 1 else 0
    if k < 1 or 2 ** k != period:
        raise ValueError("actor period must be a power of two, and at least 2")
    return build_register(vocab, [2 ** i for i in range(k)], cycle, kind="actor", **ids)


# ---- what a register model must generate -------------------------------------------------------------------------

def readback(cycle: dict, tok: int) -> int:
    return int(cycle.get(tok, cycle.get(str(tok), tok)))


def mirror_expect(prompt: list[int], n_new: int, period: int, cycle: dict) -> list[int]:
    """Tokens a mirror or an actor generates after `prompt`: token u is the read-back of token max(u - period, 0)."""
    seq = list(prompt)
    for u in range(len(prompt), len(prompt) + n_new):
        seq.append(readback(cycle, seq[max(u - period, 0)]))
    return seq[len(prompt):]


def mirror_decode(generated: list[int], period: int, inverse_cycle: dict, length: int | None = None) -> tuple[list[int], int]:
    """Recover the context a mirror received from its first `period` generated tokens. Returns (context, length).

    The mirror emits the first token (period + 1 - n) times, then tokens 1 .. n-1. Stand-ins are mapped back to the
    special tokens they stand for. Only valid when the context had at most `period` tokens. When the context starts
    with several equal tokens, the output alone does not say how many: pass `length` (for example the engine's own
    prompt token count) or the run is taken to be one token.
    """
    first, run = generated[0], 1
    while run < len(generated) and generated[run] == first:
        run += 1
    n = period + 1 - run
    if length is not None and length > n:
        run -= length - n
        n = length
    ctx = [first] + list(generated[run:run + n - 1])
    return [int(inverse_cycle.get(t, t)) for t in ctx], n


# ---- writing an instrument as a Hugging Face model folder --------------------------------------------------------

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json",
                   "added_tokens.json", "chat_template.jinja", "tokenizer.model", "generation_config.json")


def save(inst: Instrument, out_dir: str, tokenizer_dir: str, extra_meta: dict | None = None, chat_template: str | None = None) -> str:
    from safetensors.numpy import save_file

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(inst.config, f, indent=1)
    save_file({k: np.ascontiguousarray(v) for k, v in sorted(inst.tensors.items())}, os.path.join(out_dir, "model.safetensors"),
              metadata={"format": "pt"})
    for name in TOKENIZER_FILES:
        src = os.path.join(tokenizer_dir, name)
        if os.path.exists(src) and name != "generation_config.json":
            shutil.copyfile(src, os.path.join(out_dir, name))
    if chat_template:                                    # a family may pair a vocabulary with another model's template
        path = os.path.join(out_dir, "tokenizer_config.json")
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["chat_template"] = chat_template
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=1)
    meta = {"kind": inst.kind, "weights_sha256": inst.digest(), **inst.meta, **(extra_meta or {})}
    with open(os.path.join(out_dir, "instrument.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta["weights_sha256"]
