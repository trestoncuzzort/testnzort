"""The check group ``adapter``: LoRA adapters and control vectors in llama.cpp's server, against laws known in advance."""
from __future__ import annotations

import concurrent.futures as cf
import math
import os
import random
import zlib

from . import adapters as A
from . import instruments as I
from . import sidebyside as B
from . import suite as S

NAMES = ("tilt", "lift")                    # ids 0 and 1 wherever both are loaded
QUEUED = ": this engine runs requests with different adapter scales one after the other"
UNUSED = "nothing was taken from the prompt cache, so nothing was tested"


def _lora(**scales) -> list[dict]:
    return [{"id": NAMES.index(n), "scale": s} for n, s in scales.items()]


def adapter_checks(run: S.Run, only: tuple = ()):
    """`only` names parts of the group, e.g. ("attention",); the group itself runs them all."""
    if run.url:
        run.record("adapter.start", "adapters", S.INFO, note="not run: these checks start the engine with adapters on its command line")
        return
    F, fam, meta = S.Faces(run), run.fam, run.manifest["instruments"]
    folder = os.path.join(run.work_dir, "adapters")
    cycle = {int(k): int(v) for k, v in meta["actor"]["meta"]["cycle"].items()}
    period = int(meta["actor"]["meta"]["period"])
    actor = I.build_actor(fam.vocab, cycle, period=period, **fam.ids())
    path = A.write_all(A.adapters_for(fam.vocab, F.ids, actor), folder)
    ordinary = [t for t in range(1000, min(100000, fam.vocab)) if t not in cycle and t not in fam.added]
    # Tokens of plain letters. llama.cpp leaves a token that ends inside a character out of the probability records and out of
    # the tokens of a stream (issue 31451): the mirror checks that, and it is not what the checks here are for.
    letters = [t for t in ordinary if fam.decode([t]).isascii()]
    asked = S._asked(run)

    def seed(cid) -> int:
        """Fixed for each check, whatever runs beside it: the same build then gives the same verdict every time."""
        return 60001 + 1000 * (zlib.crc32(cid.encode()) % 100000)

    def prompt(cid, n) -> list[int]:
        rng = random.Random(seed(cid))
        return [rng.choice(letters) for _ in range(n)]

    def law(**scales):
        return A.dice_law(meta["dice"]["meta"], fam.vocab, scales)

    def state_faults(srv, want: list[float]) -> list[str]:
        got = [a.get("scale") for a in sorted(srv.get("/lora-adapters"), key=lambda a: a["id"])]
        return [] if got == want else [f"GET /lora-adapters says the scales are {got}, not {want}"]

    def stated(srv, cid, title, want, n=16, listed=None, **params):
        """n probability records, before any sampler, equal the law."""
        def check():
            body = srv.completion_body("x", n_predict=n, n_probs=12, seed=1, return_tokens=True, **params)
            r = srv.post("/completion", body)
            items = r["completion_probabilities"]
            bad = [] if len(items) == n else [f"{len(items)} records for {n} tokens"]
            bad += state_faults(srv, listed) if listed is not None else []
            bad += S.record_faults(items, r["tokens"], lambda pos: want, 12, F.ids, fam)
            run.judge(f"adapter.{cid}.stated", title + ": the stated probabilities", bad, expected=dict(zip(F.text, want.faces)),
                      observed=items[:1], request=body)
        run.attempt(f"adapter.{cid}.stated", title, check)

    def judge_drawn(cid, title, want, counts, other, body, idle=""):
        f, bad = S._law_verdict(counts, other, want, asked)
        run.judge(f"adapter.{cid}.drawn", f"{title}: {asked} drawn tokens", bad, note=S._fit_note(f), idle=idle, request=body,
                  expected=dict(zip(F.text, want.faces)), observed=dict(zip(F.text, counts)) | {"other": other})

    def drawn(srv, cid, title, want, **params):
        def check():
            counts, other, _, body = S.draw_native(run, srv, F, params, seed(cid))
            judge_drawn(cid, title, want, counts, other, body)
        run.attempt(f"adapter.{cid}.drawn", title, check)

    def both(srv, cid, title, want, listed=None, **params):
        stated(srv, cid, title, want, listed=listed, **params)
        drawn(srv, cid, title, want, **params)

    def at_start():
        with run.server("dice", slots=1, args=("--lora", path["tilt"]), tag="-lora") as srv:
            both(srv, "start", "one adapter given with --lora", law(tilt=1.0), listed=[1.0])

    # llama.cpp takes FNAME:SCALE apart at every colon, so it refuses the drive letter of a Windows path (common/arg.cpp). The checks
    # on --lora-scaled and --control-vector-scaled are about the scale: they give the bare name, from the file's folder.
    def scaled():
        with run.server("dice", slots=1, args=("--lora-scaled", os.path.basename(path["tilt"]) + ":0.5"), cwd=folder, tag="-lora-scaled") as srv:
            both(srv, "scaled", "--lora-scaled 0.5", law(tilt=0.5), listed=[0.5])

    def two():
        with run.server("dice", slots=1, args=("--lora", path["tilt"] + "," + path["lift"]), tag="-lora-two") as srv:
            both(srv, "two", "two adapters together", law(tilt=1.0, lift=1.0), listed=[1.0, 1.0])

    def switching():
        args = ("--lora", path["tilt"] + "," + path["lift"], "--lora-init-without-apply")
        with run.server("dice", slots=2, args=args, tag="-lora-later") as srv:
            both(srv, "init-without-apply", "--lora-init-without-apply leaves the base law", law(), listed=[0.0, 0.0])

            srv.post("/lora-adapters", _lora(tilt=0.75, lift=-0.5))
            both(srv, "post", "scales 0.75 and -0.5 set with POST /lora-adapters", law(tilt=0.75, lift=-0.5), listed=[0.75, -0.5])
            both(srv, "request", "the request's own lora field, against other global scales", law(tilt=-0.5, lift=1.25), lora=_lora(tilt=-0.5, lift=1.25))
            stated(srv, "request-one", "an adapter the request does not list counts as 0", law(lift=1.0), lora=_lora(lift=1.0), listed=[0.75, -0.5])
            stated(srv, "request-empty", "a request with an empty lora list uses no adapter", law(), lora=[])
            stated(srv, "after-request", "the next request without the field gets the global scales again", law(tilt=0.75, lift=-0.5))
            if not fam.strict_replies:
                run.attempt("adapter.chat.stated", "the lora field of a chat request", lambda: chat(srv))

    def back():
        args = ("--lora", path["tilt"] + "," + path["lift"])
        with run.server("dice", slots=2, args=args, tag="-lora-back") as srv:

            def cached():
                bad, seen, body = [], [], None
                for s in (1.0, 0.0, 1.0, 1.0, 0.0):
                    body = srv.completion_body(list(range(1000, 1100)), n_predict=4, n_probs=12, seed=1, return_tokens=True, lora=_lora(tilt=s)) | {"cache_prompt": True}
                    r = srv.post("/completion", body)
                    seen.append({"scale": s, "from the cache": (r.get("timings") or {}).get("cache_n")})
                    bad += [f"scale {s}: {x}" for x in S.record_faults(r["completion_probabilities"], r["tokens"], lambda pos, s=s: law(tilt=s), 12, F.ids, fam)]
                run.judge("adapter.cache.stated", "one prompt at scales 1, 0, 1, 1, 0 with the prompt cache on", bad, observed=seen, request=body,
                          idle="" if any(x["from the cache"] for x in seen) else UNUSED)
            run.attempt("adapter.cache.stated", "prompt cache", cached)

            def side_by_side(cid, title, jobs, why):
                """Two long requests sent at once. Every probability record must be of the request's own law; the times at which the
                tokens arrive say whether the engine worked on both at once or on one after the other."""
                def check():
                    clients = [B.Timed(srv) for _ in jobs]
                    bodies = [srv.completion_body("x", n_predict=200, n_probs=12, seed=5 + i, return_tokens=True, lora=_lora(**scales)) for i, scales in enumerate(jobs)]
                    done = B.at_once([lambda c=c, b=b: c.post("/completion", b) for c, b in zip(clients, bodies)])
                    bad = []
                    for scales, r in zip(jobs, done):
                        items = r["completion_probabilities"]
                        bad += [] if len(items) == 200 else [f"{scales}: {len(items)} records for 200 tokens"]
                        bad += [f"{scales}: {x}" for x in S.record_faults(items, r["tokens"], lambda pos: law(**scales), 12, F.ids, fam)]
                    run.judge(f"adapter.{cid}.stated", title, bad, request=bodies, **B.verdict(*B.shared(*(c.arrived for c in clients)), why))
                run.attempt(f"adapter.{cid}.stated", title, check)
            side_by_side("parallel", "two requests side by side, each with its own scale", ({"tilt": 1.0}, {"tilt": 0.0}), QUEUED)
            side_by_side("parallel-same", "two requests side by side at one scale", ({"tilt": 1.0}, {"tilt": 1.0}), "")

            def drawing_pair():
                """The same two scales, drawing at the same time on the two slots."""
                jobs = (("parallel-on", "side by side with the base law, tilt at 1", {"tilt": 1.0}), ("parallel-off", "side by side with tilt at 1, the base law", {"tilt": 0.0}))
                clients = [B.Timed(srv) for _ in jobs]
                got = B.at_once([lambda c=c, cid=cid, on=on: S.draw_native(run, c, F, {"lora": _lora(**on)}, seed(cid)) for c, (cid, _, on) in zip(clients, jobs)])
                how = B.verdict(*B.shared(*(c.arrived for c in clients)), QUEUED)
                for (cid, title, on), (counts, other, _, body) in zip(jobs, got):
                    judge_drawn(cid, title, law(**on), counts, other, body, idle=how["idle"])
            run.attempt("adapter.parallel-on.drawn", "a drawing pair", drawing_pair)

            srv.post("/lora-adapters", _lora(tilt=0.0, lift=0.0))
            both(srv, "back", "back from scale 1 to scale 0: the base law", law(), listed=[0.0, 0.0])
            srv.post("/lora-adapters", _lora(tilt=1.0, lift=1.0))
            srv.post("/lora-adapters", _lora(lift=1.0))
            stated(srv, "post-one", "POST /lora-adapters without an adapter switches it off", law(lift=1.0), listed=[0.0, 1.0])
            srv.post("/lora-adapters", [])
            stated(srv, "post-empty", "POST /lora-adapters with an empty list switches all off", law(), listed=[0.0, 0.0])

    def chat(srv):
        want = law(tilt=1.0, lift=0.5)
        body = {"messages": S.GO, "max_tokens": 16, "logprobs": True, "top_logprobs": 12, "seed": 1, "temperature": 1.0, "lora": _lora(tilt=1.0, lift=0.5)}
        items = S.message_view(srv.chat(body)["choices"][0])["records"]
        bad = [] if len(items) == 16 else [f"{len(items)} records for 16 tokens"]
        bad += S.record_faults(items, None, lambda pos: want, 12, F.ids, fam)
        run.judge("adapter.chat.stated", "the lora field of a chat request: the stated probabilities", bad, expected=dict(zip(F.text, want.faces)),
                  observed=items[:1], request=body)

    def walk():
        """Adapters on two different tensors: the embedding (swap, id 0) and the output matrix (after, id 1)."""
        with run.server("walk", slots=1, args=("--lora", path["swap"] + "," + path["after"], "--lora-init-without-apply"), tag="-lora") as srv:
            for cid, title, s, t in (("embedding", "an adapter for the embedding, scale 1", 1.0, 0.0), ("embedding-half", "the same at scale 0.5", 0.5, 0.0),
                                     ("after-face", "an adapter that acts after two faces only", 0.0, 1.0), ("both-tensors", "both together, 0.25 and -0.5", 0.25, -0.5),
                                     ("off", "both at 0", 0.0, 0.0)):
                def check(cid=cid, title=title, s=s, t=t):
                    bad, body = [], None
                    for last in [None] + list(range(10)):
                        body = srv.completion_body([F.ids[last] if last is not None else ordinary[0]], n_predict=1, n_probs=12, seed=1, return_tokens=True,
                                                   lora=[{"id": 0, "scale": s}, {"id": 1, "scale": t}])
                        r = srv.post("/completion", body)
                        want = A.walk_law(meta["walk"]["meta"], fam.vocab, last, {"swap": s, "after": t})
                        floor_tol = S.LOGPROB_TOL + A.walk_floor_tolerance(meta["walk"]["meta"], last, {"swap": s, "after": t})
                        bad += [f"after {'another token' if last is None else f'face {last}'}: {x}"
                                for x in S.record_faults(r["completion_probabilities"], r["tokens"], lambda pos: want, 12, F.ids, fam, floor_tol)]
                    run.judge(f"adapter.walk.{cid}", title + ": the law after each of the 10 faces and after another token", bad, request=body)
                run.attempt(f"adapter.walk.{cid}", title, check)

    def attention():
        """``shorter`` changes keys, which the prompt cache holds. Keys kept from another scale would give wrong tokens."""
        short = A.shorter_period(actor.meta["offsets"])
        x, y = prompt("x", 400), prompt("y", 400)

        def ask(srv, ctx, on, n=60, by_request=True, **kw):
            scale = [{"id": 0, "scale": float(on)}]
            if by_request:
                kw["lora"] = scale
            else:
                srv.post("/lora-adapters", scale)
            body = srv.completion_body(ctx, n_predict=n, temperature=0.0, return_tokens=True, **kw) | {"cache_prompt": True}
            r = srv.post("/completion", body)
            good = r["tokens"] == I.mirror_expect(ctx, n, short if on else period, cycle)
            return body, (r.get("timings") or {}).get("cache_n"), good

        with run.server("actor", slots=2, args=("--lora", path["shorter"]), tag="-lora") as srv:
            def turns(cid, title, steps, **kw):
                def check():
                    got = [(on, *ask(srv, ctx, on, **kw)) for ctx, on in steps]
                    run.judge(f"adapter.attention.{cid}", f"{title}: the actor looks {short} or {period} places back",
                              [f"request {i + 1} (scale {on}): wrong tokens" for i, (on, _, _, good) in enumerate(got) if not good],
                              observed=[{"scale": on, "from the cache": c, "right": good} for on, _, c, good in got], request=got[0][1],
                              idle="" if any(c for _, _, c, _ in got) else UNUSED)
                run.attempt(f"adapter.attention.{cid}", title, check)

            def together(cid, title, pairs, why):
                """Two pairs of requests, the two of a pair sent at once. The verdict rests on the pair that overlapped less."""
                def check():
                    got, overlap = [], []
                    for pair in pairs:
                        clients = [B.Timed(srv) for _ in pair]
                        got += B.at_once([lambda c=c, j=j: ask(c, *j, n=250) for c, j in zip(clients, pair)])
                        overlap.append(B.shared(*(c.arrived for c in clients)))
                    run.judge(f"adapter.attention.{cid}", title, [f"request {i + 1}: wrong tokens" for i, g in enumerate(got) if not g[2]],
                              observed=[{"from the cache": c, "right": good} for _, c, good in got], request=[g[0] for g in got], **B.verdict(*min(overlap), why))
                run.attempt(f"adapter.attention.{cid}", title, check)
            same = [(x, on) for on in (1, 0, 1, 1, 0, 0)]
            turns("cache", "a key adapter on and off by request, one prompt, prompt cache on", same)
            turns("global", "the same with POST /lora-adapters between the requests", same, by_request=False)
            turns("swapped-out", "two prompts in turn on one slot, so that each comes back from the prompt cache in memory",
                  [(x, 1), (y, 1), (x, 0), (y, 0), (x, 1), (y, 1)], id_slot=0)
            together("parallel", "side by side, one request with the adapter and one without", (((x, 1), (y, 0)), ((y, 1), (x, 0))), QUEUED)
            together("parallel-same", "side by side, both with the adapter, then both without", (((x, 1), (y, 1)), ((y, 0), (x, 0))), "")

    def control(cid, title, args, bits, scale, **kw):
        """The tokens say which bits were set or cleared, and the lead over the runner-up says at which scale."""
        def check():
            mask, on = sum(1 << b for b in bits), scale > 0
            still = [t for t in letters if fam.decode([t | mask if on else t & ~mask]).isascii()]      # letters after the change too
            ctx = random.Random(seed(cid)).choices(still, k=300)
            with run.server("actor", slots=1, args=args, tag="-" + cid, **kw) as srv:
                body = srv.completion_body(ctx, n_predict=100, n_probs=2, temperature=0.0, return_tokens=True)
                r = srv.post("/completion", body)
            got, tops = r["tokens"], [[p for _, _, p in S._top(x)] for x in r["completion_probabilities"]]
            want = A.steered_expect(ctx, 100, period, cycle, on=mask if on else 0, off=0 if on else mask)
            wrong = sum(a != b for a, b in zip(want, got)) + abs(len(want) - len(got))
            bad = [f"{wrong} of 100 tokens are wrong"] if wrong else []
            bad += [] if len(tops) == 100 else [f"{len(tops)} probability records for 100 tokens"]
            leads = [math.log(p[0] / p[1]) if len(p) == 2 and p[1] > 0 else math.inf for p in tops]
            design = [A.steered_lead((ctx + want)[len(ctx) + i - period], fam.vocab, bits, scale) for i in range(100)]
            off = max((abs(a - b) for a, b in zip(leads, design)), default=math.inf)
            if not off <= A.LEAD_TOL:
                bad.append(f"the stated lead over the runner-up is off by up to {off:.3g} logits: another scale or another layer")
            run.judge(f"adapter.{cid}", title, bad, note=f"leads of {min(design):.2f} to {max(design):.2f} logits, right within {off:.1e}",
                      expected={"tokens": want[:8], "leads": design[:8]}, observed={"tokens": got[:8], "leads": leads[:8]}, request=body)
        return check

    last = len(actor.meta["offsets"]) - 1
    v0, v3 = (A.write_control_vector(A.set_bits(fam.vocab, (b,)), last, os.path.join(folder, f"bit{b}.gguf")) for b in (0, 3))
    early = A.write_control_vector(A.set_bits(fam.vocab, (0,)), last - 1, os.path.join(folder, "bit0-early.gguf"))
    todo = [("adapter.start", "--lora", at_start), ("adapter.scaled", "--lora-scaled", scaled), ("adapter.two", "two adapters", two),
            ("adapter.switching", "scales changed while the server runs", switching), ("adapter.back", "adapters switched off again", back),
            ("adapter.walk", "adapters on the walk", walk), ("adapter.attention", "an adapter on the actor", attention)]
    for cid, title, args, kw in (
            ("control-two", "two control vectors: bits 0 and 3 of every token are set", ("--control-vector", v0 + "," + v3), {"bits": (0, 3), "scale": 1.0}),
            ("control-scaled", "a control vector at scale -0.5: bit 3 is cleared", ("--control-vector-scaled", os.path.basename(v3) + ":-0.5"),
             {"bits": (3,), "scale": -0.5, "cwd": folder}),
            ("control-range", "of two control vectors, only the one in the layer range works", ("--control-vector", early + "," + v3, "--control-vector-layer-range", str(last), str(last)),
             {"bits": (3,), "scale": 1.0})):
        todo.append(("adapter." + cid, title, control(cid, title, args, **kw)))
    if only:
        todo = [t for t in todo if t[0].removeprefix("adapter.") in only]
    with cf.ThreadPoolExecutor(min(run.width, len(todo))) as ex:      # each has a server of its own
        list(ex.map(lambda t: run.attempt(*t), todo))
    order = ["start", "scaled", "two", "init-without-apply", "post", "request", "request-one", "request-empty", "after-request", "chat", "cache",
             "parallel", "parallel-same", "parallel-on", "parallel-off", "back", "post-one", "post-empty", "walk", "attention"]
    run.results.sort(key=lambda r: order.index(r["id"].split(".")[1]) if r["id"].startswith("adapter.") and r["id"].split(".")[1] in order else 99)
