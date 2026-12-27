"""The check group ``adapter``: LoRA adapters and control vectors in llama.cpp's server, against laws known in advance."""
from __future__ import annotations

import concurrent.futures as cf
import os
import random
import time
import zlib

from . import adapters as A
from . import instruments as I
from . import suite as S

NAMES = ("tilt", "lift")                    # ids 0 and 1 wherever both are loaded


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
    asked = S._asked(run)

    def seed(cid) -> int:
        """Fixed for each check, whatever runs beside it: the same build then gives the same verdict every time."""
        return 60001 + 1000 * (zlib.crc32(cid.encode()) % 100000)

    def prompt(cid, n) -> list[int]:
        rng = random.Random(seed(cid))
        return [rng.choice(ordinary) for _ in range(n)]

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

    def drawn(srv, cid, title, want, **params):
        def check():
            counts, other, _, body = S.draw_native(run, srv, F, params, seed(cid))
            f, bad = S._law_verdict(counts, other, want, asked)
            run.judge(f"adapter.{cid}.drawn", f"{title}: {asked} drawn tokens", bad, note=S._fit_note(f), request=body,
                      expected=dict(zip(F.text, want.faces)), observed=dict(zip(F.text, counts)) | {"other": other})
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
                run.judge("adapter.cache.stated", "one prompt at scales 1, 0, 1, 1, 0 with the prompt cache on", bad, observed=seen, request=body)
            run.attempt("adapter.cache.stated", "prompt cache", cached)

            def side_by_side():
                """Two long requests at once, at different scales. Every probability record must be of the request's own law."""
                jobs = [("tilt at 1", {"tilt": 1.0}), ("no adapter", {"tilt": 0.0})]

                def one(job):
                    body = srv.completion_body("x", n_predict=300, n_probs=12, seed=5, return_tokens=True, lora=_lora(**job[1]))
                    t0 = time.monotonic()
                    return body, srv.post("/completion", body), t0, time.monotonic()
                with cf.ThreadPoolExecutor(2) as ex:
                    done = list(ex.map(one, jobs))
                bad = []
                for (name, scales), (_, r, _, _) in zip(jobs, done):
                    if len(r["completion_probabilities"]) != 300:
                        bad.append(f"{name}: {len(r['completion_probabilities'])} records for 300 tokens")
                    bad += [f"{name}: {x}" for x in S.record_faults(r["completion_probabilities"], r["tokens"], lambda pos: law(**scales), 12, F.ids, fam)]
                overlap = min(d[3] for d in done) - max(d[2] for d in done)
                longest = max(d[3] - d[2] for d in done)
                if overlap < longest / 4:
                    bad.append(f"the two requests overlapped for {overlap:.2f} s of {longest:.2f} s only, so nothing was tested")
                run.judge("adapter.parallel.stated", "two requests side by side, each with its own scale", bad, note=f"{overlap:.1f} s of {longest:.1f} s at the same time",
                          request=[d[0] for d in done])
            run.attempt("adapter.parallel.stated", "side by side", side_by_side)

            with cf.ThreadPoolExecutor(2) as ex:            # the drawing pair, at the same time on the two slots
                list(ex.map(lambda j: drawn(srv, *j[0], **j[1]), (
                    (("parallel-on", "side by side with the base law, tilt at 1", law(tilt=1.0)), {"lora": _lora(tilt=1.0)}),
                    (("parallel-off", "side by side with tilt at 1, the base law", law()), {"lora": _lora(tilt=0.0)}))))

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
                        bad += [f"after {'another token' if last is None else f'face {last}'}: {x}"
                                for x in S.record_faults(r["completion_probabilities"], r["tokens"], lambda pos: want, 12, F.ids, fam)]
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
                              observed=[{"scale": on, "from the cache": c, "right": good} for on, _, c, good in got], request=got[0][1])
                run.attempt(f"adapter.attention.{cid}", title, check)

            def together():
                with cf.ThreadPoolExecutor(2) as ex:
                    got = list(ex.map(lambda j: ask(srv, *j, n=250), ((x, 1), (y, 0), (y, 1), (x, 0))))
                run.judge("adapter.attention.parallel", "the same two at a time", [f"request {i + 1}: wrong tokens" for i, g in enumerate(got) if not g[2]],
                          observed=[{"from the cache": c, "right": good} for _, c, good in got], request=got[0][0])
            same = [(x, on) for on in (1, 0, 1, 1, 0, 0)]
            turns("cache", "a key adapter on and off by request, one prompt, prompt cache on", same)
            turns("global", "the same with POST /lora-adapters between the requests", same, by_request=False)
            turns("swapped-out", "two prompts in turn on one slot, so that each comes back from the prompt cache in memory",
                  [(x, 1), (y, 1), (x, 0), (y, 0), (x, 1), (y, 1)], id_slot=0)
            run.attempt("adapter.attention.parallel", "key adapter, two at a time", together)

    def control(cid, title, args, on=0, off=0, **kw):
        def check():
            ctx = prompt(cid, 300)
            with run.server("actor", slots=1, args=args, tag="-" + cid, **kw) as srv:
                body = srv.completion_body(ctx, n_predict=100, temperature=0.0, return_tokens=True)
                got = srv.post("/completion", body)["tokens"]
            want = A.steered_expect(ctx, 100, period, cycle, on=on, off=off)
            wrong = sum(a != b for a, b in zip(want, got)) + abs(len(want) - len(got))
            run.judge(f"adapter.{cid}", title, [f"{wrong} of 100 tokens are wrong"] if wrong else [], expected=want[:8], observed=got[:8], request=body)
        return check

    last = len(actor.meta["offsets"]) - 1
    v0, v3 = (A.write_control_vector(A.set_bits(fam.vocab, (b,)), last, os.path.join(folder, f"bit{b}.gguf")) for b in (0, 3))
    todo = [("adapter.start", "--lora", at_start), ("adapter.scaled", "--lora-scaled", scaled), ("adapter.two", "two adapters", two),
            ("adapter.switching", "scales changed while the server runs", switching), ("adapter.back", "adapters switched off again", back),
            ("adapter.walk", "adapters on the walk", walk), ("adapter.attention", "an adapter on the actor", attention)]
    for cid, title, args, kw in (
            ("control-two", "two control vectors: bits 0 and 3 of every token are set", ("--control-vector", v0 + "," + v3), {"on": 9}),
            ("control-scaled", "a control vector at scale -1: bit 3 is cleared", ("--control-vector-scaled", os.path.basename(v3) + ":-1"), {"off": 8, "cwd": folder}),
            ("control-range", "a control vector outside the layer range changes nothing", ("--control-vector", v3, "--control-vector-layer-range", "1", str(last - 1)), {})):
        todo.append(("adapter." + cid, title, control(cid, title, args, **kw)))
    if only:
        todo = [t for t in todo if t[0].removeprefix("adapter.") in only]
    with cf.ThreadPoolExecutor(min(run.width, len(todo))) as ex:      # each has a server of its own
        list(ex.map(lambda t: run.attempt(*t), todo))
    order = ["start", "scaled", "two", "init-without-apply", "post", "request", "request-one", "request-empty", "after-request", "chat", "cache",
             "parallel", "parallel-on", "parallel-off", "back", "post-one", "post-empty", "walk", "attention"]
    run.results.sort(key=lambda r: order.index(r["id"].split(".")[1]) if r["id"].startswith("adapter.") and r["id"].split(".")[1] in order else 99)
