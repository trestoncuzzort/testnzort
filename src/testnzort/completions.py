"""The walk through the OpenAI-style /v1/completions, for engines that take and return token ids there (vLLM).

The laws are the walk's own (docs/instruments.md): after face c the dice's law moved round by 3c places. The prompt is given as token ids and
the reply is read as token ids, so neither the tokenizer nor the chat template has a part in the result."""
from __future__ import annotations

import concurrent.futures as cf
import math

from .suite import PER_REQUEST, Faces, Run, Walk, _asked, _transitions, record_faults


def body(ids: list[int], n: int, **params) -> dict:
    return {"prompt": ids, "max_tokens": n, "temperature": 1.0, "top_p": 1.0, "return_token_ids": True, **params}


def ask(srv, request: dict) -> dict:
    return srv.post("/v1/completions", srv._with_model(request))["choices"][0]


def records(logprobs: dict) -> list[dict]:
    """The parallel lists of the completions API, one dictionary per token, in the shape the suite compares."""
    return [{"token": t, "logprob": p, "top_logprobs": [{"token": a, "logprob": q} for a, q in sorted(top.items(), key=lambda x: -x[1])]}
            for t, p, top in zip(logprobs["tokens"], logprobs["token_logprobs"], logprobs["top_logprobs"])]


def walk_checks(run: Run):
    F, walk = Faces(run), Walk(run)
    with run.server("walk") as srv:

        def reported():
            path = walk.greedy(1, 12)
            before = [1] + path[:-1]
            req = body([F.ids[1]], 12, temperature=0.0, logprobs=10)
            c = ask(srv, req)
            bad = [] if c["token_ids"] == [F.ids[i] for i in path] else [f"the greedy path is {c['text']!r}"]
            if not bad:
                bad = record_faults(records(c["logprobs"]), None, lambda pos: walk.law(before[pos]), 10, F.ids, run.fam)
            run.judge("walk.reported", "12 greedy steps: the right token and the right law at each", bad, expected="".join(F.text[i] for i in path),
                      observed=c["text"], request=req)

        def of_prompt():
            """The probability of each prompt token, which the walk fixes from the token before it."""
            faces = [1, 0, 0, 7, None, 3, 9, 2, None, None, 5, 4, 8, 6, 1]
            other = run.fam.encode("x")[0]
            ids = [other if f is None else F.ids[f] for f in faces]
            req = body(ids, 1, temperature=0.0, prompt_logprobs=0)
            got = ask(srv, req)["prompt_logprobs"]
            laws = [walk.law(f) for f in faces[:-1]]
            want = [None] + [math.log(d.floor_each if f is None else d.faces[f]) for d, f in zip(laws, faces[1:])]
            seen = [None if g is None else g[str(t)]["logprob"] for g, t in zip(got, ids)]
            bad = [] if len(seen) == len(want) else [f"{len(seen)} entries for {len(want)} prompt tokens"]
            bad += [f"token {i}: {s}, the law says {w:.7g}" for i, (s, w) in enumerate(zip(seen, want))
                    if (s is None) != (w is None) or (w is not None and abs(s - w) > 1e-5)]
            run.judge("walk.prompt", "the stated probability of each prompt token is the law after the token before it", bad, expected=want, observed=seen, request=req)

        def drawn():
            reqs = [body([F.ids[1]], PER_REQUEST, seed=20001 + i) for i in range(_asked(run) // PER_REQUEST)]
            with cf.ThreadPoolExecutor(len(reqs)) as ex:
                seqs = [[F.index.get(t) for t in c["token_ids"]] for c in ex.map(lambda b: ask(srv, b), reqs)]
            bad, note = _transitions(walk, seqs, 1)
            total = sum(map(len, seqs))
            if total != _asked(run):
                bad.append(f"{total} tokens came back, {_asked(run)} were asked for")
            counts = [sum(s.count(i) for s in seqs) for i in range(walk.k)]
            run.judge("walk.drawn", f"{total} drawn tokens follow the law of the token before each", bad, note=note, request=reqs[0],
                      observed=dict(zip(F.text, counts)) | {"other": total - sum(counts)})

        def batch():
            reqs = [body([F.ids[i % 10]], 200, seed=30 + i) for i in range(8)]
            alone = [ask(srv, b)["text"] for b in reqs]
            with cf.ThreadPoolExecutor(4) as ex:
                together = [c["text"] for c in ex.map(lambda b: ask(srv, b), reqs)]
            wrong = [i for i, (a, b) in enumerate(zip(alone, together)) if a != b]
            run.judge("walk.parallel", "8 seeded replies are the same alone and four at a time", [f"replies {wrong} differ"] if wrong else [],
                      expected=[a[:30] for a in alone], observed=[b[:30] for b in together], request=reqs[0])

        run.attempt("walk.reported", "greedy steps and laws", reported)
        run.attempt("walk.prompt", "prompt probabilities", of_prompt)
        run.attempt("walk.drawn", "drawn transitions", drawn)
        run.attempt("walk.parallel", "parallel replies", batch)
