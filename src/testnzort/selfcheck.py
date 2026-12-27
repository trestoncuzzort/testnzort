"""Check the instruments against their designed functions with the plain numpy reference: no engine involved."""
from __future__ import annotations

import numpy as np

from . import adapters as A
from . import instruments as I
from . import refmodel as R
from .actor import Actor
from .build import dice_faces
from .cases import cases_for
from .hybrid import pick_blank
from .hybridsuite import check_hybrid
from .moe import check_moe
from .tok import Family, make_glyphs
from .window_checks import check_window


def check_dice(vocab: int, faces: dict[int, float], ids: dict) -> tuple[bool, str]:
    d = I.build_dice(vocab, faces, **ids)
    design = d.tensors["lm_head.weight"][:, 0]
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 60):
        ctx = [int(v) for v in rng.integers(0, vocab, size=n)]
        logits = R.forward(d.config, d.tensors, ctx, list(range(n)))
        if not all(np.array_equal(row, design) for row in logits):
            return False, f"logits differ from the design after a context of {n} tokens"
    return True, "logits equal the designed values bit for bit at every position of 4 contexts"


def check_walk(vocab: int, faces: dict[int, float], ids: dict) -> tuple[bool, str]:
    w = I.build_walk(vocab, faces, **ids)
    toks = list(faces)
    other = next(t for t in range(vocab) if t not in faces)
    ctx = [other] + toks + [other]
    logits = R.forward(w.config, w.tensors, ctx, list(range(len(ctx))))
    for row, last in zip(logits, [None] + list(range(len(toks))) + [None]):
        design = np.full(vocab, I.DICE_FLOOR, np.float32)
        design[toks] = I.walk_logits(w.meta, last)
        if not np.array_equal(row, design):
            return False, f"logits differ from the design after {'another token' if last is None else f'face {last}'}"
    return True, f"logits equal the designed values bit for bit after each of the {len(toks)} faces and after another token"


def check_mirror(vocab: int, cycle: dict, ids: dict, period: int, lengths=None) -> tuple[bool, str]:
    m = I.build_mirror(vocab, cycle, period=period, **ids)
    rng = np.random.default_rng(1)
    ordinary = [t for t in range(vocab) if t not in cycle]
    worst = float("inf")
    for n in lengths or (1, 2, 3, period - 1, period, period + 1, 2 * period + 5):
        x = [int(rng.choice(ordinary)) for _ in range(n)]
        if cycle and n > 1:
            x[0] = next(iter(cycle))                      # start with a special token, as chat prompts do
        lg = R.forward(m.config, m.tensors, x, list(range(n)))
        want = [I.readback(cycle, x[max(t - (period - 1), 0)]) for t in range(n)]
        if lg.argmax(-1).tolist() != want:
            return False, f"wrong token at some position of a context of {n} tokens"
        top2 = np.sort(lg, -1)[:, -2:]
        worst = min(worst, float((top2[:, 1] - top2[:, 0]).min()))
    x = [int(rng.choice(ordinary)) for _ in range(min(7, period - 1))]
    gen = I.mirror_expect(x, period, period, cycle)
    if not follows(m, x, gen):
        return False, "generation differs from the formula"
    ctx, n = I.mirror_decode(gen, period, {v: k for k, v in cycle.items()})
    if n != len(x) or ctx != x:
        return False, "decoding the generated tokens does not give the prompt back"
    return worst == 2 * I.BETA, f"right at every position, smallest output margin {worst!r} (designed: exactly {2 * I.BETA:.0f})"


def follows(inst, prompt: list[int], reply: list[int]) -> bool:
    """Would greedy decoding write `reply` after `prompt`? One pass over both is enough: if every token of the reply is
    the top one given what stands before it, step-by-step decoding cannot leave it."""
    seq = prompt + reply
    at = list(range(len(prompt) - 1, len(seq) - 1))
    return R.forward(inst.config, inst.tensors, seq, at).argmax(-1).tolist() == reply


def adversarial_prompts(vocab: int, n: int, early: int, rng) -> list[tuple[str, list[int]]]:
    """Prompts whose early positions differ from one another as much as they can."""
    bits = I.code_bits(vocab)
    full = (1 << bits) - 1
    lo = full - (vocab - 1)                                  # tokens >= lo have their bitwise complement in the vocabulary
    pick = lambda size=None: rng.integers(lo, vocab, size=size)
    a = int(pick())
    out = [("random", [int(v) for v in pick(n)]), ("one token repeated", [a] * n),
           ("a token and its complement alternating", [a if i % 2 == 0 else full - a for i in range(n)])]
    y = [int(v) for v in pick(n)]
    for i in range(0, early - 1, 2):
        y[i + 1] = full - y[i]
    out.append(("complement pairs in the early part", y))
    for k in (3, 4, 5, 7):
        q = [int(v) for v in pick(n)]
        for i in range(early):
            q[i] = a if (i // k) % 2 == 0 else full - a
        out.append((f"blocks of {k} then their complement", q))
    return out


def check_actor(vocab: int, cycle: dict, ids: dict, period: int, length: int | None = None) -> tuple[bool, str]:
    act = I.build_actor(vocab, cycle, period=period, **ids)
    rng = np.random.default_rng(2)
    length = length or period * 3
    worst, total = float("inf"), 0
    for name, x in adversarial_prompts(vocab, length, period, rng):
        pos = list(range(length))
        lg = R.forward(act.config, act.tensors, x, pos)
        want = [I.readback(cycle, x[max(t - (period - 1), 0)]) for t in pos]
        if lg.argmax(-1).tolist() != want:
            return False, f"wrong token with the prompt '{name}'"
        top2 = np.sort(lg, -1)[:, -2:]
        worst = min(worst, float((top2[:, 1] - top2[:, 0]).min()))
        total += len(pos)
    return worst >= 2 * I.BETA - 0.001, f"right at all {total} positions of 8 hostile prompts, smallest output margin {worst:.5f}"


def check_scripts(fam: Family, manifest: dict) -> tuple[bool, str]:
    actor = Actor(fam, manifest)
    cases = cases_for(fam)
    for case in cases:
        content, out = actor.message(case["reply"], tail=5)
        if len(fam.encode(content)) + 5 != actor.period + 1:      # SEP + exactly `period` tokens up to the end of the prompt
            return False, f"case {case['id']}: wrong length"
        if fam.decode([t for t in out if t != fam.eos]) != case["reply"]:
            return False, f"case {case['id']}: script does not decode to the reply"
    return True, f"{len(cases)} scripted replies survive translation, tokenization and padding exactly"


def selfcheck(fam: Family, quick: bool = False, only: tuple = ()) -> bool:
    glyphs = make_glyphs(fam)
    ids = fam.ids()
    manifest = {"glyphs": glyphs.to_json(), "instruments": {"actor": {"meta": {"period": 256, "cycle": {str(k): v for k, v in glyphs.cycle.items()}}}}}
    checks = [("dice", lambda: check_dice(fam.vocab, dice_faces(fam), ids)),
              ("walk", lambda: check_walk(fam.vocab, dice_faces(fam), ids)),
              ("mirror, 16 tokens", lambda: check_mirror(fam.vocab, glyphs.cycle, ids, 16)),
              ("actor, 256 tokens", lambda: check_actor(fam.vocab, glyphs.cycle, ids, 256)),
              ("scripts", lambda: check_scripts(fam, manifest)),
              ("hybrid", lambda: check_hybrid(fam.vocab, glyphs.cycle, ids, pick_blank(fam, glyphs))),
              ("moe", lambda: check_moe(fam.vocab, dice_faces(fam), ids)),
              ("window", lambda: check_window(fam.vocab, glyphs.cycle, ids)),
              ("adapter, dice", lambda: A.check_dice(fam.vocab, dice_faces(fam), ids)),
              ("adapter, walk", lambda: A.check_walk(fam.vocab, dice_faces(fam), ids)),
              ("adapter, actor", lambda: A.check_actor(fam.vocab, glyphs.cycle, ids)),
              ("adapter, control", lambda: A.check_control(fam.vocab, glyphs.cycle, ids))]
    if not quick:
        checks.insert(3, ("mirror, 256 tokens", lambda: check_mirror(fam.vocab, glyphs.cycle, ids, 256, lengths=(300,))))
    ok = True
    if only:
        checks = [c for c in checks if c[0].split(",")[0] in only]
    for name, fn in checks:
        good, note = fn()
        ok = ok and good
        print(f"  {'PASS' if good else 'FAIL'}  {name:20} {note}", flush=True)
    return ok
