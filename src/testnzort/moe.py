"""A known-answer model with a mixture-of-experts layer, in the Mixtral format.

In such a layer a small gate scores the experts for each token, the best k are run, and their outputs are added with
weights made from the scores. Here the scores are set by hand from the last token, and every expert writes a law of its
own, so for every token it is known which experts run, with which weights, and what distribution comes out.

The definition: section 2.1 of "Mixtral of Experts" (arXiv 2401.04088), output = sum_i G(x)_i E_i(x) with
G = Softmax(TopK(x W_g)). Taking the softmax over all experts, keeping the best k and dividing by their sum, as
llama.cpp and Hugging Face transformers do, is the same function.

See docs/instruments.md for the construction and its arithmetic.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .instruments import CONTEXT, DICE_FLOOR, NORM_EPS, ROPE_BASE, WALK_GRID, Instrument, hadamard

HIDDEN = 64             # stream width: 16 places for the class of the token, 40 for the experts' laws, 8 unused
CLASSES = 16            # rows of the Hadamard matrix; the ten faces and "any other token" use eleven of them
CLASS_AMP = 2.0         # 16 entries of size 2 among 64 give a mean square of exactly 1
EXPERTS, USED = 8, 2    # Mixtral's numbers
MULTIPLIERS = (1, 3, 7, 9)   # the numbers below 10 that share no factor with 10: i -> m * i + s is a permutation of 0..9
SIGNAL = 2.0 ** -10     # what an expert writes; so small that the last norm does not see it
GATE = 32.0             # silu(32) = 32 / (1 + e^-32) = 32 in 32-bit floats
FAR = 20.0              # a sole expert scores +20 and the others at most -20

LN3, LN1_5, LN9 = (round(math.log(r) / WALK_GRID) * WALK_GRID for r in (3.0, 1.5, 9.0))

# Last token -> (what the case is for, the designed scores of the experts that matter). Face numbers, then None for any
# other token. Every expert not named scores lower than the named ones, each differently (`gate_scores`).
ROUTING = {
    0: ("one expert", {0: FAR}),
    1: ("one expert", {5: FAR}),
    2: ("weights 3 : 1", {1: LN3, 6: 0.0}),
    3: ("weights 3 : 2, the later expert first", {7: LN1_5, 2: 0.0}),
    4: ("weights 9 : 1", {3: LN9, 4: 0.0}),
    5: ("equal scores, both chosen", {2: 1.0, 4: 1.0}),
    6: ("near tie for the second place, the earlier expert ahead by 2^-10", {3: 2.0, 1: 1.0, 6: 1.0 - WALK_GRID}),
    7: ("near tie for the second place, the later expert ahead by 2^-10", {3: 2.0, 6: 1.0, 1: 1.0 - WALK_GRID}),
    8: ("equal scores for the second place: the definition leaves it open", {7: 2.0, 0: 1.0, 5: 1.0}),
    9: ("weights 11 : 9", {6: 0.2001953125, 0: 0.0}),
    None: ("weights 7 : 3", {4: 0.84765625, 5: 0.0}),
}


def gate_scores() -> np.ndarray:
    """scores[expert, class]. Class 10 and the five unused ones are "any other token"."""
    s = np.zeros((EXPERTS, CLASSES))
    for c in range(CLASSES):
        named = ROUTING.get(c, ROUTING[None])[1]
        base = -FAR if len(named) == 1 else -1.0
        rest = [e for e in range(EXPERTS) if e not in named]
        for e, x in named.items():
            s[e, c] = x
        for rank, e in enumerate(rest):
            s[e, c] = base - 0.25 * rank
    return s


def law_place(expert: int, cls: int) -> int:
    """Which of the 40 laws an expert writes after a token of this class: 4 multipliers times 10 shifts. After the ten faces
    an expert goes through all shifts of one multiplier. After any other token it takes the next multiplier, so its eleven
    laws are all different, and so are the eight experts' laws after any one token."""
    return 10 * ((expert + cls // 10) % 4) + (3 * cls + 5 * (expert // 4)) % 10


def build_moe(vocab: int, faces: dict[int, float], *, bos, eos, pad, floor: float = DICE_FLOOR) -> Instrument:
    """Two blocks. The router and the experts of the first do the work; the second adds zero. It is there because an
    engine may run the last block for the last position only, while the first one sees every token of a prompt."""
    toks, probs = list(faces), list(faces.values())
    if len(toks) != 10 or abs(sum(probs) - 1.0) > 1e-9:
        raise ValueError("this instrument needs ten faces whose probabilities sum to 1")
    H = hadamard(CLASSES).astype(np.float64)
    logit = [round(math.log(p) / WALK_GRID) * WALK_GRID for p in probs]
    cls = np.full(vocab, 10)
    cls[toks] = np.arange(10)
    z = lambda *shape: np.zeros(shape, np.float32)

    t: dict[str, np.ndarray] = {}
    emb = z(vocab, HIDDEN)
    emb[:, :CLASSES] = CLASS_AMP * H[cls]
    t["model.embed_tokens.weight"] = emb
    for i in range(2):
        p = f"model.layers.{i}."
        for n in ("q", "k", "v", "o"):
            t[p + f"self_attn.{n}_proj.weight"] = z(HIDDEN, HIDDEN)
        t[p + "input_layernorm.weight"] = np.ones(HIDDEN, np.float32)
        t[p + "post_attention_layernorm.weight"] = np.ones(HIDDEN, np.float32)
        t[p + "block_sparse_moe.gate.weight"] = z(EXPERTS, HIDDEN)
        for e in range(EXPERTS):
            for w, shape in (("w1", (CLASSES, HIDDEN)), ("w2", (HIDDEN, CLASSES)), ("w3", (CLASSES, HIDDEN))):
                t[p + f"block_sparse_moe.experts.{e}.{w}.weight"] = z(*shape)
    t["model.norm.weight"] = np.ones(HIDDEN, np.float32)

    p = "model.layers.0.block_sparse_moe."
    scores = gate_scores()
    decode = H / (CLASSES * CLASS_AMP)                       # row c times the class part of the stream is 1 for class c, else 0
    t[p + "gate.weight"][:, :CLASSES] = scores @ decode
    for e in range(EXPERTS):
        t[p + f"experts.{e}.w1.weight"][:, 0] = GATE / CLASS_AMP      # column 0 of the Hadamard matrix is all ones
        t[p + f"experts.{e}.w3.weight"][:, :CLASSES] = decode
        for c in range(CLASSES):
            t[p + f"experts.{e}.w2.weight"][CLASSES + law_place(e, min(c, 10)), c] = SIGNAL / GATE
    head = z(vocab, HIDDEN)
    head[:, CLASSES:CLASSES + 40] = floor / SIGNAL
    for place in range(40):
        head[toks, CLASSES + place] = [logit[(MULTIPLIERS[place // 10] * i - place % 10) % 10] / SIGNAL for i in range(10)]
    t["lm_head.weight"] = head

    cfg = {
        "architectures": ["MixtralForCausalLM"], "model_type": "mixtral", "vocab_size": int(vocab), "hidden_size": HIDDEN,
        "intermediate_size": CLASSES, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 4,
        "head_dim": HIDDEN // 4, "hidden_act": "silu", "max_position_embeddings": CONTEXT, "rms_norm_eps": NORM_EPS,
        "rope_theta": ROPE_BASE, "tie_word_embeddings": False, "attention_dropout": 0.0, "sliding_window": None,
        "num_local_experts": EXPERTS, "num_experts_per_tok": USED, "output_router_logits": False, "router_jitter_noise": 0.0,
        "initializer_range": 0.02, "use_cache": True, "torch_dtype": "float32",
        "bos_token_id": bos, "eos_token_id": eos, "pad_token_id": pad,
    }
    meta = {"faces": {str(k): v for k, v in faces.items()}, "floor": floor, "logits": logit, "experts": EXPERTS, "used": USED,
            "scores": scores[:, :11].tolist()}
    return Instrument("moe", cfg, t, meta)


# ---- what the model must compute ----------------------------------------------------------------------------------

def _cls(last: int | None) -> int:
    return 10 if last is None else last


def short_scores(meta: dict) -> dict[str, list]:
    """The scores that come out where a graphics card multiplies the gate matrix with 11 significant bits instead of 24. llama.cpp does
    that on purpose for matrices of 32-bit floats, and only when several tokens are worked on at once. At b13642:
      CUDA, from 4 tokens: TF32 (ggml-cuda/mma.cuh#L1242, mmvf.cu#L1071; cuBLAS in its TF32 mode, llama.cpp pull request 26112).
      Vulkan, above 4 tokens: 16-bit floats, for the scores as well (exact at 4 and short at 8, measured on an RTX 5050).
    The rest of the arithmetic of this instrument comes out right in 11 bits; the gate's entries need up to 15."""
    H = hadamard(CLASSES).astype(np.float64)
    scores = np.zeros((meta["experts"], CLASSES))
    scores[:, :11] = meta["scores"]
    scores[:, 11:] = scores[:, 10:11]                        # the unused classes are "any other token" too
    half = lambda x: np.float16(np.float32(x)).astype(np.float64)
    gate = half(scores @ (H / (CLASSES * CLASS_AMP))) @ (CLASS_AMP * H)
    return {"gate matrix in 11 bits": gate[:, :11].tolist(), "gate matrix and scores in 11 bits": half(gate)[:, :11].tolist()}


def weights(meta: dict, last: int | None, k: int | None = None) -> list[dict[int, float]]:
    """The experts chosen after face number `last` (None: any other token) and their weights. More than one answer only
    where equal scores straddle the cut between chosen and not chosen: the definition does not say which one wins."""
    s = [row[_cls(last)] for row in meta["scores"]]
    k = k or meta["used"]
    cut = sorted(s, reverse=True)[k - 1]
    sure, tied = [e for e in range(len(s)) if s[e] > cut], [e for e in range(len(s)) if s[e] == cut]
    out = []
    for pick in itertools.combinations(tied, k - len(sure)):
        chosen = sure + list(pick)
        top = max(s[e] for e in chosen)
        g = [math.exp(s[e] - top) for e in chosen]
        out.append({e: x / sum(g) for e, x in zip(chosen, g)})
    return out


def expert_logits(meta: dict, expert: int, last: int | None) -> list[float]:
    """The law one expert writes: the designed logits of the faces, in face order."""
    place = law_place(expert, _cls(last))
    return [meta["logits"][(MULTIPLIERS[place // 10] * i - place % 10) % 10] for i in range(10)]


def mixed_logits(meta: dict, last: int | None, mix: dict[int, float]) -> list[float]:
    """The faces' logits for a given mixture: the weighted sum of the experts' logits. Every other token has
    floor * sum(weights), which is the floor when the weights sum to 1."""
    laws = {e: expert_logits(meta, e, last) for e in mix}
    return [sum(w * laws[e][i] for e, w in mix.items()) for i in range(10)]


def exact(mix: dict[int, float]) -> bool:
    """Is this mixture free of rounding in 32-bit floats? One expert has the whole weight, or two share it equally."""
    w = sorted((x for x in mix.values() if x > 1e-15), reverse=True)
    return len(w) == 1 or w == [0.5, 0.5]


# ---- the reference check, with no engine --------------------------------------------------------------------------

U = 2.0 ** -24                             # the rounding unit of 32-bit floats


def logit_tolerance(k: int, size: float) -> float:
    """Bound on the error of a mixed logit whose terms are at most `size` in 32-bit floats: see docs/instruments.md."""
    return (10 + 2 * k) * U * size


def check_moe(vocab: int, faces: dict[int, float], ids: dict) -> tuple[bool, str]:
    from . import refmoe

    m = build_moe(vocab, faces, **ids)
    toks = list(faces)
    other = next(t for t in range(vocab) if t not in faces)
    order = [None, *range(10), None, *reversed(range(10)), None]
    ctx = [other if c is None else toks[c] for c in order]
    same, worst = 0, 0.0
    for k in (1, 2, 3, 8):
        logits = refmoe.forward(dict(m.config, num_experts_per_tok=k), m.tensors, ctx, list(range(len(ctx))))
        for row, last in zip(logits, order):
            seen = []
            for mix in weights(m.meta, last, k):
                want = np.full(vocab, m.meta["floor"])
                want[toks] = mixed_logits(m.meta, last, mix)
                err = np.abs(row - want)
                if exact(mix):
                    seen.append(np.array_equal(row, want.astype(np.float32)))
                else:
                    near = err[toks].max() <= logit_tolerance(k, -min(m.meta["logits"]))
                    seen.append(bool(near and err.max() <= logit_tolerance(k, -m.meta["floor"])))
                    worst = max(worst, float(err[toks].max())) if seen[-1] else worst
                same += seen[-1] and exact(mix)
            if not any(seen):
                return False, f"logits differ from the design after {'another token' if last is None else f'face {last}'} with k = {k}"
    return True, (f"right after each of the 10 faces and another token with k = 1, 2, 3 and 8: bit for bit at {same} positions, "
                  f"else within {worst:.1e} on the faces")


# ---- GGUF ---------------------------------------------------------------------------------------------------------

GGUF_NAMES = {"block_sparse_moe.gate.weight": "ffn_gate_inp.weight", "block_sparse_moe.experts.w1.weight": "ffn_gate_exps.weight",
              "block_sparse_moe.experts.w2.weight": "ffn_down_exps.weight", "block_sparse_moe.experts.w3.weight": "ffn_up_exps.weight"}


def merged(tensors: dict) -> dict:
    """The tensors as GGUF holds them: the matrices of a block's experts stacked, expert by expert. Any other model's
    tensors come back as they are."""
    out, stacks = {}, {}
    for name, a in tensors.items():
        head, sep, tail = name.partition(".experts.")
        if sep:
            e, w = tail.split(".", 1)
            stacks.setdefault(f"{head}.experts.{w}", {})[int(e)] = a
        else:
            out[name] = a
    return out | {name: np.stack([s[e] for e in range(len(s))]) for name, s in stacks.items()}


def add_expert_counts(writer, cfg: dict) -> None:
    if "num_local_experts" in cfg:
        writer.add_expert_count(cfg["num_local_experts"])
        writer.add_expert_used_count(cfg["num_experts_per_tok"])
