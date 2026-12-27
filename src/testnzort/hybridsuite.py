"""The checks of the ``hybrid`` instrument: one part without an engine (for selfcheck), one group against llama.cpp's server.

The group asks what an engine does with state that is not in the attention cache: is it cleared between unrelated prompts,
taken up again at the right place when prompts share a beginning, kept apart between slots, written to disk and read back,
rolled back after a refused draft, and left alone by a context shift. Every expected reply is hybrid.expect(prompt).
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import os
import random

import numpy as np

from . import hybrid as H
from . import instruments as I
from . import refhybrid as R


# ---- without an engine -------------------------------------------------------------------------------------------

def check_hybrid(vocab: int, cycle: dict, ids: dict, blank: int) -> tuple[bool, str]:
    m = H.build_hybrid(vocab, cycle, blank=blank, **ids)
    period, delay = m.meta["period"], m.meta["delay"]
    rng = np.random.default_rng(3)
    ordinary = np.array([t for t in range(vocab) if t not in cycle and t != blank])
    prompt = lambda n: [int(v) for v in rng.choice(ordinary, size=n)]
    wanted = lambda x: [I.readback(cycle, x[t - delay]) if t >= delay else blank for t in range(len(x))]
    run = lambda session, x: session.feed(x, list(range(len(x))))

    # every position of prompts of many lengths; the last one holds special tokens and the tokens hardest to tell apart
    worst, long = float("inf"), prompt(2 * period + 5)
    near = [blank ^ (1 << b) for b in range(m.meta["bits"]) if blank ^ (1 << b) < vocab]
    hard = (list(cycle)[:40] + near + [blank, near[0], blank]) * 3 + prompt(period)
    for x in ([prompt(n) for n in (1, 2, 3, period - 1, period, period + 1)] + [long, hard]):
        lg = run(R.Session(m.config, m.tensors), x)
        if lg.argmax(-1).tolist() != wanted(x):
            return False, f"wrong token at some position of a context of {len(x)} tokens"
        top2 = np.sort(lg, -1)[:, -2:]
        worst = min(worst, float((top2[:, 1] - top2[:, 0]).min()))

    # the reply formula, step by step decoding included (see selfcheck.follows)
    x = prompt(7)
    reply = H.expect(x, 2 * period, m.meta)
    if R.forward(m.config, m.tensors, x + reply, list(range(6, 6 + len(reply)))).argmax(-1).tolist() != reply:
        return False, "generation differs from the formula"

    # the same with the state handed from piece to piece, and what a lost state does
    s, got, at = R.Session(m.config, m.tensors), [], 0
    for size in (1, 1, 2, 3, 200, 1, len(long)):
        piece = long[at:at + size]
        got, at = got + run(s, piece).argmax(-1).tolist(), at + len(piece)
    if got != wanted(long):
        return False, "a context fed in pieces gives other tokens"
    cut, x = period + 40, prompt(2 * period + 40)            # long enough for every place where the loss can show
    s = R.Session(m.config, m.tensors)
    s.feed(x[:cut])
    s.clear_conv()
    got, want = run(s, x[cut:]).argmax(-1).tolist(), wanted(x)[cut:]
    wrong = {cut + i for i, (a, b) in enumerate(zip(want, got)) if a != b}
    shows = set(H.lost_state_shows(m.meta, cut))
    if not shows <= wrong:
        return False, f"a lost convolution state does not show at positions {sorted(shows - wrong)}, where it must"

    # context shifts: the reply goes on as if nothing had been dropped. The reply is fed in pieces with a shift after each;
    # if every token of it is the top one given what stands before it, step-by-step decoding cannot leave it.
    s = R.Session(m.config, m.tensors)
    x = prompt(60)
    reply = H.expect(x, 900, m.meta)
    fed, got = x + reply[:-1], []
    while fed:
        piece, fed = fed[:400 - s.next], fed[400 - s.next:]
        got += run(s, piece).argmax(-1).tolist()
        s.shift(1, (s.next - 1) // 2)
    if got[len(x) - 1:] != reply:
        return False, "the reply changes after a context shift"
    return worst == 2 * H.BETA - H.BLANK, (f"right at every position, whole, in pieces and across context shifts; smallest output margin {worst!r} "
                                           f"(designed: exactly {2 * H.BETA - H.BLANK:.0f}); a lost state shows at all {len(shows)} designed places and {len(wrong - shows)} more")


# ---- against llama.cpp's server ----------------------------------------------------------------------------------

def _difference(want: list[int], got: list[int]) -> str:
    wrong = [i for i, (a, b) in enumerate(zip(want, got)) if a != b]
    if len(want) != len(got):
        return f"{len(got)} tokens, not {len(want)}"
    return f"{len(wrong)} of {len(want)} tokens wrong, at places {wrong[:16]}{' ...' if len(wrong) > 16 else ''}"


def hybrid_checks(run):
    title0 = "a model with convolution state"
    if "hybrid" not in run.manifest["instruments"]:
        run.record("hybrid.start", title0, "info", note="not run: these models were built without the hybrid instrument (build --only ...,hybrid)")
        return
    meta = run.manifest["instruments"]["hybrid"]["meta"]
    period = int(meta["period"])
    rng = random.Random(20261227)
    skip = {int(k) for k in meta["cycle"]} | set(run.fam.added) | {int(meta["blank"])}
    ordinary = [t for t in range(1000, min(100000, run.fam.vocab)) if t not in skip]

    def prompt(n):
        return [rng.choice(ordinary) for _ in range(n)]

    def ask(srv, ctx, n=period, **kw):
        body = srv.completion_body(ctx, n_predict=n, temperature=0.0, return_tokens=True, **kw)
        return body, srv.post("/completion", body)

    def reused(r):
        return (r.get("timings") or {}).get("cache_n")

    def faults(ctx, r, n=period):
        want = H.expect(ctx, n, meta)
        bad = [] if r["tokens"] == want else [f"prompt of {len(ctx)}: {_difference(want, r['tokens'])}"]
        if (r.get("tokens_evaluated"), r.get("tokens_predicted")) != (len(ctx), n):
            bad.append(f"counts {r.get('tokens_evaluated')} and {r.get('tokens_predicted')} for {len(ctx)} and {n} tokens")
        return bad

    def raw():
        """Prompts around the places where an engine cuts them: 512 tokens go through the model at a time. The short ones
        come longest first: state left over from an earlier prompt shows only after a prompt shorter than a period."""
        with run.server("hybrid", slots=1, ctx=4096) as srv:
            for name, lengths in (("short", [period + 1, period, period - 1, 40, 3, 2, 1]), ("long", [511, 512, 513, 514, 700, 1030, 2060])):
                bad, body = [], None
                for n in lengths:
                    ctx = prompt(n)
                    body, r = ask(srv, ctx)
                    bad += faults(ctx, r)
                run.judge(f"hybrid.raw.{name}", f"reads prompts back without the prompt cache (lengths {lengths})", bad,
                          expected="every generated token equals the formula", observed=bad or "all exact", request=body)

    def reuse():
        """One slot, the prompt cache on. An engine may reuse as much or as little as it likes; the reply is the same."""
        a, b = prompt(300), prompt(20)
        longer = a + H.expect(a, period, meta) + prompt(30)
        steps = [("first", "a prompt on an empty slot", a), ("same", "the same prompt again", a),
                 ("continued", "the prompt, its reply and more", longer), ("tail", "a prompt that differs in its last two tokens", longer[:-2] + prompt(2)),
                 ("branch", "the first prompt with another continuation", a + prompt(40)),
                 ("shorter", "the beginning of an earlier prompt", a[:200]), ("unrelated", "a short prompt that shares nothing", b),
                 ("back", "the first prompt after an unrelated one", a), ("back-longer", "the first prompt and more", a + prompt(9))]
        counts = {}
        with run.server("hybrid", slots=1, ctx=4096, tag="-reuse") as srv:
            for name, title, ctx in steps:
                body, r = ask(srv, ctx, cache_prompt=True)
                counts[name] = reused(r)
                bad, risk = faults(ctx, r), len(H.places_at_risk(meta, counts[name] or 0, len(ctx), period))
                run.judge(f"hybrid.reuse.{name}", f"with the prompt cache on: {title}", bad,
                          note="" if bad else f"{counts[name]} of {len(ctx)} prompt tokens reused; wrong state there would change {risk} tokens of the reply" + (" or more" if risk else ""),
                          expected="every generated token equals the formula", observed=bad or "all exact", request=body)
        if counts["continued"] is not None:
            run.judge("hybrid.reuse.used", "a continued conversation really continues from kept state", [] if counts["continued"] else ["no token was reused, so nothing was tested"],
                      expected="more than 0 tokens reused", observed=counts)

    def parallel():
        """Pairs of different prompts sent together to two slots; every third pair shares its first 60 tokens."""
        shared, pairs = prompt(60), []
        for i in range(12):
            p = [prompt(rng.choice([2, 3, 17, 90, 230, 300, 520])) for _ in range(2)]
            pairs.append([shared + q for q in p] if i % 3 == 0 else p)
        bad = []
        with run.server("hybrid", slots=2, ctx=4096, tag="-parallel") as srv, cf.ThreadPoolExecutor(2) as ex:
            for _ in range(2):
                for pair in pairs:
                    for ctx, (_, r) in zip(pair, ex.map(lambda c: ask(srv, c, cache_prompt=True), pair)):
                        bad += faults(ctx, r)
        run.judge("hybrid.parallel", f"{4 * len(pairs)} requests, two at a time on two slots, each read back their own prompt", bad,
                  expected="0 wrong", observed=bad or "all exact", request={"pairs": pairs, "n_predict": period, "temperature": 0.0, "cache_prompt": True})

    def shared_prefix():
        """Several slots, one beginning: with --kv-unified llama.cpp lets a slot take over the tokens another slot has
        read. A convolution's state cannot be cut at the end of the shared part, so it must be taken at the right moment."""
        bad, taken, risk, body = [], [], 0, None
        with run.server("hybrid", slots=3, ctx=4096, args=("--kv-unified",), tag="-shared") as srv, cf.ThreadPoolExecutor(3) as ex:
            for size in (290, 600, 40):
                start = prompt(size)
                for _ in range(2):                          # sent together, then again with other endings
                    jobs = [start + prompt(k) for k in (7, 25, 60)]
                    for ctx, (body, r) in zip(jobs, ex.map(lambda c: ask(srv, c, cache_prompt=True), jobs)):
                        bad += faults(ctx, r)
                        taken.append(reused(r))
                        risk += len(H.places_at_risk(meta, reused(r) or 0, len(ctx), period))
            several = prompt(120)
            many, r = ask(srv, several, n_cmpl=3)
            replies = r if isinstance(r, list) else [r]
        run.judge("hybrid.shared-prefix", "prompts that share their beginning, sent together to three slots of one cache", bad,
                  note=f"prompt tokens reused: {taken}; wrong state there would change {risk} tokens or more",
                  idle="" if any(taken) else "no prompt took over a token of another one, so nothing was tested", expected="0 wrong", observed=bad or "all exact", request=body)
        bad = [f for x in replies for f in faults(several, x)] + ([] if len(replies) == 3 else [f"{len(replies)} completions, not 3"])
        run.judge("hybrid.n", "three completions of one prompt are three times the one right reply", bad, expected="3 right replies", observed=bad or "all exact", request=many)

    def slot_save():
        from .suite import slot_file_faults
        folder = os.path.join(run.work_dir, "slots-hybrid")
        os.makedirs(folder, exist_ok=True)
        a, b, c, more = prompt(150), prompt(170), prompt(90), prompt(20)
        file = {"filename": "hybrid.bin"}
        # without the prompt cache in memory, which would hand the same tokens back if the restore did nothing
        with run.server("hybrid", slots=2, ctx=4096, args=("--slot-save-path", folder + os.sep, "--cache-ram", "0"), tag="-slots") as srv:
            def on(slot, ctx, n=period):
                return ask(srv, ctx, n, cache_prompt=True, id_slot=slot)
            on(0, a, 1)
            saved = srv.post("/slots/0?action=save", file)
            on(1, c, 1)
            for name, title, slot, ctx, least in (
                    ("same-slot", "after another prompt used the slot", 0, a + more, len(a) - 1),
                    ("other-slot", "into the other slot", 1, a + more[::-1], len(a) - 1),
                    ("branch", "and then left two tokens before its end", 0, a[:-2] + more, 0)):
                on(slot, b, 1)
                restored = srv.post(f"/slots/{slot}?action=restore", file)
                body, r = on(slot, ctx)
                bad, n = faults(ctx, r) + slot_file_faults(saved, restored, len(a)), reused(r)
                if n is not None and n < least:
                    bad.append(f"only {n} of {len(a)} restored tokens were used")
                run.judge(f"hybrid.slot-restore.{name}", f"a saved prompt restored {title} is continued correctly", bad, note=f"{n} of {len(a)} restored tokens used",
                          idle="" if n else "no restored token was used, so nothing of the restored state was tested",
                          expected=f"right tokens, at least {least} of them from the restored state", observed={"saved": saved.get("n_saved"), "reused": n, "wrong": bad}, request=body)

    def context_shift():
        """No block looks further back than 89 places, and a shift in a context of 512 leaves more than that behind the
        gap. What a block finds there was worked out before the shift, so the reply goes on as if nothing had been dropped."""
        ctx, n = prompt(60), 900
        with run.server("hybrid", slots=1, ctx=512, args=("--context-shift",), tag="-shift") as srv:
            body, r = ask(srv, ctx, n)
        bad = faults(ctx, r, n)
        if not r.get("truncated"):
            bad.append("the engine reports no context shift, so nothing was tested")
        run.judge("hybrid.context-shift", f"{n} tokens in a context of 512: the reply survives the context shifts", bad, expected=f"{n} right tokens", observed=bad or "all exact", request=body)

    def draft():
        """Drafts guessed from repeated text. The prompt repeats a phrase with a new ending each time, so the guesses are
        right for a while and then wrong, and the engine has to take the wrong ones out of the convolutions' state."""
        phrase = prompt(14)
        ctx = [t for _ in range(12) for t in phrase + prompt(5)]
        args = ("--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "12")
        with run.server("hybrid", slots=1, ctx=4096, args=args, tag="-draft") as srv:
            body, r = ask(srv, ctx, 2 * period)
        t = r.get("timings") or {}
        tried, taken = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        bad = faults(ctx, r, 2 * period)
        if not 0 < taken < tried:
            bad.append(f"{taken} of {tried} drafted tokens were accepted, so a refused draft was not tested")
        run.judge("hybrid.draft", "refused drafts leave no trace in the state", bad, note="" if bad else f"{taken} of {tried} drafted tokens accepted",
                  expected="every generated token equals the formula", observed=bad or "all exact", request=body)

    def cache_reuse():
        """The prompt A B C and then A C D, with leave to move the cached C one place down. The attention cache may be
        moved; the state after A B C is not the state after A C. See tools/hybrid_cache_reuse.py for longer cases."""
        a, b, c, d = (run.fam.encode(ch)[0] for ch in "ABCD")
        ctx, bad = [a, c, d], []
        with run.server("hybrid", slots=1, ctx=2048, args=("--cache-ram", "0"), tag="-cache-reuse") as srv:
            for least in (0, 1):                            # 0 is the control: the same two requests without reuse
                ask(srv, [a, b, c], 1, cache_prompt=True)
                body, r = ask(srv, ctx, cache_prompt=True, n_cache_reuse=least)
                wrong = faults(ctx, r)
                if wrong and b in r["tokens"]:
                    wrong.append(f"token {r['tokens'].index(b)} of the reply is B, which is not in the prompt")
                bad += [f if least else f"without reuse: {f}" for f in wrong]
        run.judge("hybrid.cache-reuse", "the prompt A C D after A B C, with n_cache_reuse 1, is answered from its own state", bad, note="" if bad else f"{reused(r)} of {len(ctx)} prompt tokens reused",
                  expected="every generated token equals the formula", observed=bad or "all exact", request={"first": [a, b, c], "second": body})

    def scripted():
        """The family's scripted replies, chat template, parser and streaming included, with this model as the actor: for
        prompts of at least one period it computes the actor's function."""
        from .suite import actor_checks
        actor_checks(_AsActor(run))

    for cid, title, fn in (("hybrid.raw", "raw prompts", raw), ("hybrid.reuse", "prompt cache", reuse), ("hybrid.parallel", "two slots", parallel),
                           ("hybrid.shared-prefix", "a shared beginning", shared_prefix),
                           ("hybrid.slot-restore", "slot save and restore", slot_save), ("hybrid.context-shift", "context shift", context_shift),
                           ("hybrid.draft", "drafts", draft), ("hybrid.cache-reuse", "cache reuse", cache_reuse), ("hybrid.actor", "scripted replies", scripted)):
        run.attempt(cid, title, fn)


class _AsActor:
    """The same run with the hybrid in the actor's place; what it records is filed under hybrid.actor.*"""

    def __init__(self, run):
        entry = run.manifest["instruments"]["hybrid"]
        self.__dict__.update(copy.copy(run.__dict__))
        self._run = run
        self.manifest = {**run.manifest, "instruments": {**run.manifest["instruments"], "actor": entry}}

    def __getattr__(self, name):                            # only what Run's class defines; its data is copied above
        return getattr(type(self._run), name).__get__(self)

    def server(self, kind, *, tag="", **kw):
        return self._run.server("hybrid", tag=tag + "-as-actor", **kw)

    def attempt(self, cid, title, fn):
        if cid != "actor.raw":                              # it reads prompts shorter than a period, where the two differ by design
            self._run.attempt("hybrid." + cid, title, fn)

    def record(self, cid, title, verdict, **kw):
        self._run.record("hybrid." + cid, title, verdict, **kw)
