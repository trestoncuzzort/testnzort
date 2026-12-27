"""Low-rank adapters (LoRA) and control vectors with a designed effect on the instruments.

An adapter holds two small matrices A and B for a weight W of the model. Applied at scale s it makes the engine compute
with W + s * (alpha / rank) * B A (arXiv 2106.09685, section 4.1; the scale s is the engine's own addition). On an
instrument the result of that update can be worked out on paper, for any scale and for several adapters together:

``tilt``, ``lift``   for the dice's output matrix: add s * delta to the logits of the faces.
``after``            for the walk's output matrix: adds s * delta to the faces' logits after two chosen faces only.
``swap``             for the walk's embedding: after one face the walk goes on as if another had come, and the reverse.
``shorter``          for a key matrix of the actor: the last layer looks 64 places back in place of 128.

A control vector is added to the stream after a layer. ``set_bits`` makes the actor read back every token with chosen
bits of its id set, or cleared at scale -1.

See docs/drafts/adapters.md for the arithmetic.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from . import instruments as I
from . import laws as L
from . import refmodel as R
from .ggufio import _unpermute, gguf_name

EMBED, HEAD = "model.embed_tokens.weight", "lm_head.weight"

# What each adapter adds to the logits of the ten faces at scale 1. Multiples of 1/8, so every product below is exact.
TILT = (-2.0, -1.0, 0.0, 0.5, -1.0, 1.0, 0.25, 2.0, 1.5, 3.0)
LIFT = (1.0, -2.0, 0.5, 0.0, 1.5, -1.0, 2.0, -0.5, 0.125, 1.0)
AFTER = {3: TILT, 7: LIFT}      # face just seen -> what is added then
SWAP = (1, 4)
SHORTER = 64
CVEC_STEP = 4.0                 # added to an entry that is -1 or +1: its sign is then the sign of the step


@dataclass
class Adapter:
    """Pairs in the layout of the paper and of PEFT: A is (rank, inputs), B is (outputs, rank). For an embedding the
    input is the one-hot token, so A has one column per token."""
    name: str
    base: str
    alpha: float
    pairs: dict[str, tuple[np.ndarray, np.ndarray]]

    def delta(self, tensor: str, scale: float) -> np.ndarray:
        """The update of one weight of the instrument, in the shape of that weight."""
        a, b = (m.astype(np.float64) for m in self.pairs[tensor])
        d = scale * self.alpha / a.shape[0] * (b @ a)
        return d.T if tensor == EMBED else d


def merged(inst: I.Instrument, applied: list[tuple[Adapter, float]]) -> dict[str, np.ndarray]:
    """The instrument's weights with the updates added: what the engine must compute with."""
    out = dict(inst.tensors)
    for name in {n for ad, _ in applied for n in ad.pairs}:
        w = inst.tensors[name].astype(np.float64)
        for ad, scale in applied:
            if name in ad.pairs:
                w = w + ad.delta(name, scale)
        out[name] = w.astype(np.float32)
    return out


# ---- the designs --------------------------------------------------------------------------------------------------

def _head_pair(vocab: int, faces: list[int], delta, reads: np.ndarray, sums, factor: float):
    """Face i is served by rank row i mod r. Row j of A turns the stream into sums[j]; B undoes that and the factor."""
    r = len(sums)
    b = np.zeros((vocab, r), np.float32)
    for i, (tok, d) in enumerate(zip(faces, delta)):
        b[tok, i % r] = d / (sums[i % r] * factor)
    return reads.astype(np.float32), b


def tilt(vocab: int, faces: list[int]) -> Adapter:
    """Rank 2, alpha 4: alpha / rank is 2."""
    a = np.zeros((2, I.DICE_HIDDEN))
    a[0, [0, 3]] = 1.0                                  # the dice's stream is all ones, so row 0 reads 2 ...
    a[1, 4:12] = 0.5                                    # ... and row 1 reads 4
    return Adapter("tilt", "dice", 4.0, {HEAD: _head_pair(vocab, faces, TILT, a, (2.0, 4.0), 2.0)})


def lift(vocab: int, faces: list[int]) -> Adapter:
    """Rank 4, alpha 2: alpha / rank is 1/2. Row j reads 2^j."""
    a = np.zeros((4, I.DICE_HIDDEN))
    for j in range(4):
        a[j, :2 ** j] = 1.0
    return Adapter("lift", "dice", 2.0, {HEAD: _head_pair(vocab, faces, LIFT, a, (1.0, 2.0, 4.0, 8.0), 0.5)})


def after(vocab: int, faces: list[int]) -> Adapter:
    """Rank 2, alpha 8. Row j of A is the Hadamard row of face c_j divided by 16: it reads 1 after that face, else 0."""
    a = I.hadamard(I.DICE_HIDDEN)[list(AFTER)] / I.DICE_HIDDEN
    b = np.zeros((vocab, 2), np.float32)
    for j, d in enumerate(AFTER.values()):
        b[faces, j] = np.array(d) / 4.0
    return Adapter("after", "walk", 8.0, {HEAD: (a.astype(np.float32), b)})


def swap(vocab: int, faces: list[int]) -> Adapter:
    """Rank 1, alpha 1/2. The embeddings of two faces, H[x] and H[y], change places at scale 1."""
    x, y = SWAP
    h = I.hadamard(I.DICE_HIDDEN)
    a = np.zeros((1, vocab), np.float32)
    a[0, faces[x]], a[0, faces[y]] = 1.0, -1.0
    return Adapter("swap", "walk", 0.5, {EMBED: (a, ((h[y] - h[x]) * 2.0)[:, None].astype(np.float32))})


def shorter(actor: I.Instrument) -> Adapter:
    """Rank 1, alpha 2. Only column 0 of a key matrix is used, so a rank of 1 can replace what a head looks for."""
    offsets = actor.meta["offsets"]
    old, layer = offsets[-1], len(offsets) - 1
    if SHORTER > 1 + sum(offsets[:-1]) or old == SHORTER:
        raise ValueError("this actor's last layer cannot be given that offset")
    amp, theta = math.sqrt(I.SCORE * math.sqrt(I.HEAD_DIM) / I.USED_PAIRS), I.rope_theta()
    a, b = np.zeros((1, I.HIDDEN), np.float32), np.zeros((I.HIDDEN, 1), np.float32)
    a[0, 0] = 0.5                                       # 0.5 * alpha / rank = 1
    for j in range(I.USED_PAIRS):                       # head 0
        b[j, 0] = amp * (math.cos(theta[j] * SHORTER) - math.cos(theta[j] * old))
        b[j + I.PAIRS, 0] = amp * (math.sin(theta[j] * SHORTER) - math.sin(theta[j] * old))
    return Adapter("shorter", "actor", 2.0, {f"model.layers.{layer}.self_attn.k_proj.weight": (a, b)})


def shorter_period(offsets: list[int]) -> int:
    """The period of the actor with ``shorter`` at scale 1. Between 0 and 1 the head looks at two places: no design."""
    return sum(offsets[:-1]) + SHORTER + 1


# ---- the designed laws --------------------------------------------------------------------------------------------

def dice_law(meta: dict, vocab: int, scales: dict[str, float]) -> L.Dist:
    logits = list(meta["logits"].values())
    s, t = scales.get("tilt", 0.0), scales.get("lift", 0.0)
    return L.from_logits([x + s * a + t * b for x, a, b in zip(logits, TILT, LIFT)], meta["floor"], vocab - len(logits))


def walk_logits(meta: dict, last: int | None, scales: dict[str, float]) -> tuple[list[float], float]:
    """Logits of the faces, and of every other token, after face `last` (None: after any other token).

    With ``swap`` at scale s the stream after face x is (1 - s) H[x] + s H[y]. The two rows are orthogonal, so its root
    mean square is m = sqrt((1 - s)^2 + s^2), and the final norm divides by it. The output matrix is linear."""
    s = scales.get("swap", 0.0)
    mix = {last: 1.0}
    if last in SWAP:
        mix = {last: 1.0 - s, SWAP[1 - SWAP.index(last)]: s}
    m = math.sqrt(sum(w * w for w in mix.values()))
    out = [0.0] * len(meta["logits"])
    for c, w in mix.items():
        extra = AFTER.get(c, [0.0] * len(out))
        for i, x in enumerate(I.walk_logits(meta, c)):
            out[i] += w / m * (x + scales.get("after", 0.0) * extra[i])
    return out, meta["floor"] * sum(mix.values()) / m


def walk_floor_tolerance(meta: dict, last: int | None, scales: dict[str, float]) -> float:
    """What a stated log-probability of a token that is no face may be off by, beyond the engine's own log-softmax. The final
    norm multiplies by an inverse square root; graphics cards may give that 2 units in the last place off (CUDA's rsqrtf and
    Vulkan's inversesqrt), which is up to 2 * 2^-23 of itself and moves a floor of -40 / m by as much: 1.35e-5 at most. The
    faces' logits are smaller, at most 6.6, and stay inside the ordinary tolerance."""
    return 2 * 2.0 ** -23 * abs(walk_logits(meta, last, scales)[1])


def walk_law(meta: dict, vocab: int, last: int | None, scales: dict[str, float]) -> L.Dist:
    faces, floor = walk_logits(meta, last, scales)
    return L.from_logits(faces, floor, vocab - len(faces))


# ---- control vectors ----------------------------------------------------------------------------------------------

def set_bits(vocab: int, bits: tuple[int, ...]) -> np.ndarray:
    """A direction for the stream after the actor's last layer: +4 on the entries that carry these bits of the token."""
    v = np.zeros(I.HIDDEN, np.float32)
    v[[I.HIDDEN - I.code_bits(vocab) + b for b in bits]] = CVEC_STEP
    return v


def steered_lead(token: int, vocab: int, bits: tuple[int, ...], scale: float) -> float:
    """By how many logits the right token leads the runner-up when `token` is read back and ``set_bits`` was added at `scale`.

    An entry of a chosen bit is c + 4 * scale, c being -1 or +1, and every other entry of the stream is -1 or +1. The final
    norm divides them all by their root mean square m. A token that differs from the right one in the bit of entry h has
    2 * BETA * |h| / m less, so the runner-up differs in the bit with the smallest |h|. The tokens read back say only which
    sign each entry has, the same for every scale above 1/4; the lead changes with the scale through m."""
    h = [(1.0 if token >> b & 1 else -1.0) + (CVEC_STEP * scale if b in bits else 0.0) for b in range(I.code_bits(vocab))]
    m = math.sqrt((I.HIDDEN - len(h) + sum(x * x for x in h)) / I.HIDDEN)
    top = sum(1 << b for b, x in enumerate(h) if x > 0)
    return 2 * I.BETA / m * min(abs(x) for b, x in enumerate(h) if top ^ (1 << b) < vocab)


def steered_expect(prompt: list[int], n_new: int, period: int, cycle: dict, on: int = 0, off: int = 0) -> list[int]:
    """What the actor writes when the bits in mask `on` are set, and those in `off` cleared, in every token it reads back."""
    seq = list(prompt)
    for u in range(len(prompt), len(prompt) + n_new):
        seq.append(I.readback(cycle, (seq[max(u - period, 0)] | on) & ~off))
    return seq[len(prompt):]


# ---- files --------------------------------------------------------------------------------------------------------

def write_adapter(ad: Adapter, path: str, heads: int) -> str:
    """As convert_lora_to_gguf.py writes it: B of a query or key matrix permuted like the matrix, A of the embedding
    transposed."""
    import gguf
    w = gguf.GGUFWriter(path, "llama")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_name(f"{ad.name}-{ad.base}")
    w.add_float32("adapter.lora.alpha", ad.alpha)
    for name, (a, b) in sorted(ad.pairs.items()):
        if name.endswith(("q_proj.weight", "k_proj.weight")):
            b = _unpermute(b, heads)
        w.add_tensor(gguf_name(name) + ".lora_a", np.ascontiguousarray(a.T if name == EMBED else a, dtype=np.float32))
        w.add_tensor(gguf_name(name) + ".lora_b", np.ascontiguousarray(b, dtype=np.float32))
    _finish(w)
    return path


def write_control_vector(direction: np.ndarray, layer: int, path: str) -> str:
    import gguf
    w = gguf.GGUFWriter(path, "controlvector")
    w.add_string("controlvector.model_hint", "llama")
    w.add_uint32("controlvector.layer_count", 1)
    w.add_tensor(f"direction.{layer}", np.ascontiguousarray(direction, dtype=np.float32))
    _finish(w)
    return path


def _finish(w) -> None:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def adapters_for(vocab: int, faces: list[int], actor: I.Instrument) -> dict[str, Adapter]:
    return {ad.name: ad for ad in (tilt(vocab, faces), lift(vocab, faces), after(vocab, faces), swap(vocab, faces), shorter(actor))}


def write_all(adapters: dict[str, Adapter], folder: str) -> dict[str, str]:
    os.makedirs(folder, exist_ok=True)
    heads = {"dice": I.HEADS_FLAT, "walk": I.HEADS_FLAT, "actor": I.HEADS}
    return {n: write_adapter(ad, os.path.join(folder, n + ".gguf"), heads[ad.base]) for n, ad in adapters.items()}


# ---- the reference: the numpy forward pass with the updates applied, against the designed laws ---------------------

SCALES = (0.0, 0.5, 1.0, 1.5, -1.0)
# A logit here is a sum of 64 products of at most 400 in all, so 32-bit floats put it off by at most 64 * 2^-24 * 400 = 0.0015,
# and a lead by twice that. At the scales asked for, 1 and -1/2, the lead changes by 2.5 or more per unit: a scale 1% off shows.
LEAD_TOL = 0.005
LOGIT_TOL = 2e-5                 # the scaled norm of ``swap`` is worked out in 32-bit floats: a few units in the last place of 57


def _same(row: np.ndarray, faces: list[int], want: list[float], floor: float) -> bool:
    design = np.full(len(row), floor, np.float64)
    design[faces] = want
    return bool(np.abs(row - design).max() <= LOGIT_TOL)


def check_dice(vocab: int, faces: dict[int, float], ids: dict) -> tuple[bool, str]:
    d, toks = I.build_dice(vocab, faces, **ids), list(faces)
    ads, base, n = (tilt(vocab, toks), lift(vocab, toks)), list(d.meta["logits"].values()), 0
    for s in SCALES:
        for t in SCALES:
            row = R.forward(d.config, merged(d, [(ads[0], s), (ads[1], t)]), [toks[0], 5, toks[3]])[0]
            if not _same(row, toks, [x + s * a + t * b for x, a, b in zip(base, TILT, LIFT)], I.DICE_FLOOR):
                return False, f"logits differ from the design with tilt at {s} and lift at {t}"
            n += 1
    return True, f"tilt and lift give the designed logits at {n} pairs of scales"


def check_walk(vocab: int, faces: dict[int, float], ids: dict) -> tuple[bool, str]:
    w, toks = I.build_walk(vocab, faces, **ids), list(faces)
    ads, n = (swap(vocab, toks), after(vocab, toks)), 0
    other = next(t for t in range(vocab) if t not in faces)
    lasts = [None] + list(range(len(toks)))
    for s, t in ((0.0, 0.0), (1.0, 0.0), (0.5, 0.0), (0.0, 1.0), (0.25, -0.5), (1.0, 1.0)):
        rows = R.forward(w.config, merged(w, [(ads[0], s), (ads[1], t)]), [other] + toks, list(range(len(lasts))))
        for row, last in zip(rows, lasts):
            if not _same(row, toks, *walk_logits(w.meta, last, {"swap": s, "after": t})):
                return False, f"logits differ from the design after face {last}, with swap at {s} and after at {t}"
            n += 1
    return True, f"swap and after give the designed logits in {n} cases (6 pairs of scales, 11 last tokens)"


def check_actor(vocab: int, cycle: dict, ids: dict, period: int = 256) -> tuple[bool, str]:
    from .selfcheck import adversarial_prompts
    act = I.build_actor(vocab, cycle, period=period, **ids)
    ad, offsets, worst, total = shorter(act), act.meta["offsets"], float("inf"), 0
    for scale, p in ((0.0, period), (1.0, shorter_period(offsets))):
        tensors = merged(act, [(ad, scale)])
        for name, x in adversarial_prompts(vocab, period + 100, period, np.random.default_rng(3))[:4]:
            lg = R.forward(act.config, tensors, x, list(range(len(x))))
            if lg.argmax(-1).tolist() != [I.readback(cycle, x[max(t - (p - 1), 0)]) for t in range(len(x))]:
                return False, f"wrong token with shorter at {scale} and the prompt '{name}'"
            top2 = np.sort(lg, -1)[:, -2:]
            worst, total = min(worst, float((top2[:, 1] - top2[:, 0]).min())), total + len(x)
    return worst >= 2 * I.BETA - 0.01, f"shorter at 0 and 1: right at all {total} positions, smallest output margin {worst:.4f}"


def check_control(vocab: int, cycle: dict, ids: dict, period: int = 256, bits: tuple = (0, 3)) -> tuple[bool, str]:
    """The forward pass with an identity for its output matrix returns the stream; the rest is written out here."""
    act = I.build_actor(vocab, cycle, period=period, **ids)
    rng, mask, worst = np.random.default_rng(4), sum(1 << b for b in bits), float("inf")
    x = [int(v) for v in rng.integers(0, vocab // 2, size=period + 60)]
    stream = R.forward(act.config, act.tensors | {HEAD: np.eye(I.HIDDEN, dtype=np.float32)}, x, list(range(len(x))))
    for scale in (0.0, 1.0, -1.0, 0.5, -0.5, 3.0):
        h = stream + scale * set_bits(vocab, bits)
        lg = h / np.sqrt((h * h).mean(-1, keepdims=True)) @ act.tensors[HEAD].T
        on, off = (mask if scale > 0 else 0), (mask if scale < 0 else 0)
        want = [I.readback(cycle, (x[max(t - (period - 1), 0)] | on) & ~off) for t in range(len(x))]
        if lg.argmax(-1).tolist() != want:
            return False, f"wrong token with the control vector at {scale}"
        top2 = np.sort(lg, -1)[:, -2:]
        lead = top2[:, 1] - top2[:, 0]
        design = np.array([steered_lead(x[max(t - (period - 1), 0)], vocab, bits, scale) for t in range(len(x))])
        if np.abs(lead - design).max() > LEAD_TOL / 10:
            return False, f"with the control vector at {scale} the lead is off by up to {np.abs(lead - design).max():.2g}"
        if abs(scale) <= 1:
            worst = min(worst, float(lead.min()))
    return worst > 25, (f"bits {list(bits)} left alone, set and cleared at 6 scales: right at all {6 * len(x)} positions, each with the designed lead; "
                        f"smallest at scales up to 1: {worst:.2f}")
