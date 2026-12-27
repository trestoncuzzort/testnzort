"""The checks on the mixture-of-experts instrument (`moe.py`) against llama.cpp's server.

The last token decides which experts run, so a reply visits many routing cases, and the record of each position must
show the law of the token before it."""
from __future__ import annotations

import concurrent.futures as cf
import json
import math

from . import laws as L
from . import moe as M
from . import sidebyside as B
from . import stats
from . import suite as S
from .llamacpp import REQUEST_TIMEOUT

RECORDS = 12                       # alternatives asked for at each position: the ten faces and two other tokens
ENGINE_TOL = S.LOGPROB_TOL         # for the engine's own log-softmax, as in the dice's checks
OTHER_COUNTS = (1, 3, 8)           # experts per token tried besides the file's own 2, through llama.cpp's --override-kv


class Moe:
    """The instrument as the checks need it."""

    def __init__(self, run):
        self.meta = run.manifest["instruments"]["moe"]["meta"]
        self.fam = run.fam
        self.ids, self.text = [int(t) for t in self.meta["faces"]], self.meta["face_text"]
        self.index = {t: i for i, t in enumerate(self.ids)}
        self.others = run.fam.vocab - len(self.ids)
        self.other = next(t for t in run.fam.encode("the") if t not in self.index)
        self.cases = [*range(10), None]
        self.compared, self.shortened = 0, {}              # records judged, and those that follow a law of `short_laws`
        # on a graphics card a record may also follow the law of a gate matrix read with 11 bits, to the same tolerance
        self.short = {how: {**self.meta, "scores": s} for how, s in M.short_scores(self.meta).items()} if run.gpu_layers else {}
        self.names = {c: "other" if c is None else f"after-{self.text[c]}" for c in self.cases}

    def token(self, case) -> int:
        return self.other if case is None else self.ids[case]

    def laws(self, case, k: int | None = None) -> list[tuple[dict, L.Dist]]:
        """Every (mixture, distribution) the definition allows after this case's token."""
        return [(mix, L.from_logits(M.mixed_logits(self.meta, case, mix), self.meta["floor"], self.others))
                for mix in M.weights(self.meta, case, k)]

    def short_laws(self, case, k: int | None = None) -> list[tuple[dict, L.Dist, str]]:
        """The same where the gate matrix is read with fewer bits, and how. Empty unless the engine is on a graphics card."""
        return [(mix, L.from_logits(M.mixed_logits(self.meta, case, mix), self.meta["floor"], self.others), how)
                for how, meta in self.short.items() for mix in M.weights(meta, case, k)]

    def prompt(self, case, length: int) -> list[int]:
        """Tokens of every class in turn, so that every expert has rows to work on, and the case's own token last."""
        around = [self.token(self.cases[(7 * i + 3) % 11]) for i in range(length - 1)]
        return around + [self.token(case)]

    def said(self, mix: dict) -> str:
        return " + ".join(f"{w:.4f} x expert {e}" for e, w in mix.items() if w > 1e-15)


def record_faults(moe: Moe, item: dict, law: L.Dist, k: int, token: int | None) -> tuple[list[str], float]:
    """Compare one probability record with one law. Returns what is wrong and the largest difference of a face's log p."""
    # an error d in the logits moves a log-probability by at most twice d
    size = -min(moe.meta["logits"])
    tol = ENGINE_TOL + 2 * M.logit_tolerance(k, size)
    tol_floor = ENGINE_TOL + M.logit_tolerance(k, -moe.meta["floor"]) + M.logit_tolerance(k, size)
    want = dict(zip(moe.text, law.faces))
    top, bad, worst, seen = S._top(item), [], 0.0, set()
    if len(top) != RECORDS:
        bad.append(f"{len(top)} alternatives, {RECORDS} were asked for")
    for text, tid, p in top:
        face = text in want
        diff = abs(math.log(p) - math.log(want.get(text, law.floor_each))) if p > 0 else math.inf
        if face:
            seen.add(text)
            worst = max(worst, diff)
            if tid is not None and tid != moe.ids[moe.text.index(text)]:
                bad.append(f"alternative {text!r} carries id {tid}")
        if not diff <= (tol if face else tol_floor):
            bad.append(f"{text!r}: {p:.9g}, designed {want.get(text, law.floor_each):.9g}")
    if seen != set(want):
        bad.append(f"the faces {sorted(set(want) - seen)} are missing from the alternatives")
    own = want.get(item.get("token"))
    if own is None or not abs(math.log(max(S._own(item), 1e-300)) - math.log(own)) <= tol:
        bad.append(f"the chosen token {item.get('token')!r} has probability {S._own(item):.9g}, designed {own}")
    if token is not None and item.get("id") != token:
        bad.append(f"the record is for id {item.get('id')}, but the token generated there is {token}")
    return bad, worst


def reply_faults(moe: Moe, case, items: list[dict], tokens: list[int], n: int, k: int = M.USED) -> tuple[list[str], float, dict]:
    """Compare every record of a reply with the law of the token before it. Also returns which allowed mixture was seen
    after each token where the definition allows more than one."""
    bad, worst, choice = [], 0.0, {}
    if len(items) != n or len(tokens) != n:
        return [f"{len(items)} records and {len(tokens)} tokens, {n} were asked for"], worst, choice
    last = case
    for pos, (item, tok) in enumerate(zip(items, tokens)):
        tries = [(record_faults(moe, item, law, k, tok), mix) for mix, law in moe.laws(last, k)]
        (faults, diff), mix = min(tries, key=lambda x: (len(x[0][0]), x[0][1]))
        if faults:
            for short_mix, law, how in moe.short_laws(last, k):
                again, d = record_faults(moe, item, law, k, tok)
                if not again:
                    faults, diff = again, d
                    mix = next((m for _, m in tries if set(m) == set(short_mix)), short_mix)
                    moe.shortened[how] = moe.shortened.get(how, 0) + 1
                    break
        moe.compared += 1
        if faults:
            bad.append(f"record {pos}, {moe.names[last]}: " + "; ".join(faults[:3]))
        else:
            worst = max(worst, diff)
            if len(tries) > 1:
                choice.setdefault(moe.names[last], set()).add(moe.said(mix))
        if tok not in moe.index:
            return bad + [f"token {tok} is not a face"], worst, choice
        last = moe.index[tok]
    return bad, worst, choice


def moe_checks(run):
    moe = Moe(run)
    seen_choice: dict = {}

    def ask(srv, case, n, seed, length=24, **params):
        return srv.completion_body(moe.prompt(case, length), n_predict=n, n_probs=RECORDS, seed=seed, return_tokens=True, **params)

    def judge_replies(cid, title, replies, note="", idle=""):
        """replies: (case, request, records, tokens, extra faults)"""
        bad, worst = [], 0.0
        for case, body, items, tokens, extra in replies:
            faults, diff, choice = reply_faults(moe, case, items, tokens, body["n_predict"])
            bad += extra + [f"{moe.names[case]}: {f}" for f in faults]
            worst = max(worst, diff)
        run.judge(cid, title, bad, note=f"largest difference of a log-probability {worst:.1e}{note}", idle=idle, expected="the designed law at every position",
                  observed=[{"case": moe.names[c], "tokens": t[:16], "first record": i[:1]} for c, _, i, t, _ in replies[:2]], request=replies[0][1])

    def plain(srv, case, seed):
        body = ask(srv, case, 48, seed)
        r = srv.post("/completion", body)
        return body, r["completion_probabilities"], r["tokens"]

    def routing(srv, case):
        """One step after this case's token, with a short and a long prompt of mixed tokens before it."""
        allowed = moe.laws(case)
        bad, worst, got = [], 0.0, []
        for length in (24, 700):
            body = ask(srv, case, 1, 1, length)
            r = srv.post("/completion", body)
            faults, diff, choice = reply_faults(moe, case, r["completion_probabilities"], r["tokens"], 1)
            bad += [f"{length}-token prompt: {f}" for f in faults]
            worst = max(worst, diff)
            got.append({t: p for t, _, p in S._top(r["completion_probabilities"][0])} if r["completion_probabilities"] else None)
            for name, mixes in choice.items():
                seen_choice.setdefault(name, set()).update(mixes)
        run.judge(f"moe.routing.{moe.names[case]}", f"{M.ROUTING[case][0]}: {' or '.join(moe.said(m) for m, _ in allowed)}", bad,
                  note=f"largest difference of a log-probability {worst:.1e}",
                  expected=[{"mixture": {str(e): w for e, w in m.items()}, "law": dict(zip(moe.text, d.faces))} for m, d in allowed],
                  observed=got, request={**body, "prompt": f"{length} token ids, the last one {moe.token(case)}"})

    def path(srv):
        replies = []
        for i, case in enumerate(moe.cases):
            body, items, tokens = plain(srv, case, 100 + i)
            replies.append((case, body, items, tokens, []))
        reached = {moe.index.get(t) for _, _, _, tokens, _ in replies for t in tokens[:-1]}
        extra = "" if len(reached) == 10 else f"; only {len(reached)} of 10 faces came up"
        judge_replies("moe.path", "11 sampled replies of 48 tokens: the right law at every position", replies, extra)

    def streamed(srv):
        replies = []
        for i, case in enumerate(moe.cases):
            body, _, want = plain(srv, case, 200 + i)
            events = srv.post_stream("/completion", body)
            items = [x for e in events for x in e.get("completion_probabilities") or []]
            tokens = [t for e in events if not e.get("stop") for t in e.get("tokens") or []]
            extra = [f"error event: {e['error']}" for e in events if "error" in e]
            if tokens != want:
                extra.append(f"{moe.names[case]}: the streamed tokens differ from the plain ones")
            replies.append((case, dict(body, stream=True), items, tokens, extra))
        judge_replies("moe.stream", "streamed: the same tokens and the right law at every position, for each routing case", replies)

    def cached(srv):
        replies, reused = [], []
        for i, case in enumerate(moe.cases):
            body, _, want = plain(srv, case, 300 + i)
            body = dict(body, cache_prompt=True, id_slot=0)
            for _ in range(2):                             # the second time the prompt is in the slot already
                r = srv.post("/completion", body)
            n = (r.get("timings") or {}).get("cache_n", 0)
            reused.append(n)
            extra = [] if r["tokens"] == want else [f"{moe.names[case]}: the tokens differ from those without the cache"]
            if not n:
                extra.append(f"{moe.names[case]}: nothing was taken from the cache, so the check shows nothing")
            replies.append((case, body, r["completion_probabilities"], r["tokens"], extra))
        judge_replies("moe.cache", "with the prompt in the cache: the same tokens and the right law at every position", replies,
                      f"; {min(reused)} to {max(reused)} of 24 prompt tokens reused")

    def pairs(srv):
        replies, overlap = [], []
        for i, case in enumerate(moe.cases):
            two = [(case, 400 + i), (moe.cases[(i + 4) % 11], 500 + i)]        # neighbours in the batch use other experts
            alone = [plain(srv, c, seed) for c, seed in two]
            for _ in range(3):                             # again, if a busy machine kept the two apart
                clients = [B.Timed(srv) for _ in two]
                both = B.at_once([lambda c=c, a=a: c.post("/completion", a[0]) for c, a in zip(clients, alone)])
                for (c, _), (body, _, want), r in zip(two, alone, both):
                    extra = [] if r["tokens"] == want else [f"{moe.names[c]}: the tokens differ from those of the request alone"]
                    replies.append((c, body, r["completion_probabilities"], r["tokens"], extra))
                n, of = B.shared(*(c.arrived for c in clients))
                if n >= B.SHARE * of:
                    break
            overlap.append((n, of))
        how = B.verdict(*min(overlap))                     # the pair that overlapped least decides
        judge_replies("moe.pair", "two requests side by side: the same tokens as alone and the right law at every position", replies,
                      f"; in each of 11 pairs at least {how['note']}", idle=how["idle"])

    def tie():
        """Which expert the engine takes where the definition leaves it open. Information, not a verdict."""
        run.record("moe.tie", "the expert taken when two score the same for the last place", S.INFO,
                   expected={moe.names[c]: [moe.said(m) for m in M.weights(moe.meta, c)] for c in moe.cases if len(M.weights(moe.meta, c)) > 1},
                   observed={k: sorted(v) for k, v in seen_choice.items()},
                   note="; ".join(f"{k}: {' and '.join(sorted(v))}" for k, v in seen_choice.items()))

    with run.server("moe", slots=4, ctx=4096) as srv:
        for case in moe.cases:
            run.attempt(f"moe.routing.{moe.names[case]}", "routing", lambda c=case: routing(srv, c))
        run.attempt("moe.tie", "tie", tie)
        run.attempt("moe.path", "sampled replies", lambda: path(srv))
        run.attempt("moe.stream", "streamed", lambda: streamed(srv))
        run.attempt("moe.cache", "prompt cache", lambda: cached(srv))
        run.attempt("moe.pair", "two at once", lambda: pairs(srv))
    if run.url:
        return
    for k in OTHER_COUNTS:
        def count_check(k=k):
            with run.server("moe", args=("--override-kv", f"llama.expert_used_count=int:{k}"), tag=f"-k{k}", slots=1, ctx=4096) as srv:
                bad, worst, choices, first = [], 0.0, {}, None
                for case in moe.cases:
                    body = ask(srv, case, 1, 1)
                    first = first or body
                    r = srv.post("/completion", body)
                    faults, diff, choice = reply_faults(moe, case, r["completion_probabilities"], r["tokens"], 1, k)
                    bad += faults
                    worst = max(worst, diff)
                    choices |= {n: sorted(v) for n, v in choice.items()}
                note = f"largest difference of a log-probability {worst:.1e}" + (f"; open tie: {json.dumps(choices)}" if choices else "")
                run.judge(f"moe.experts-{k}", f"the same file with {k} of 8 experts per token: the right law in all 11 cases", bad, note=note,
                          expected={moe.names[c]: [moe.said(m) for m in M.weights(moe.meta, c, k)] for c in moe.cases}, request=first)
        run.attempt(f"moe.experts-{k}", f"{k} experts per token", count_check)
    if moe.short:
        run.record("moe.gate-precision", "on a graphics card: how many bits of the gate matrix the engine used", S.INFO, observed=moe.shortened,
                   note="; ".join(f"{n} of {moe.compared} probability records follow the law of the {how}" for how, n in moe.shortened.items())
                   or f"all {moe.compared} probability records follow the law of the full 24 bits")


def moe_draw_checks(run):
    """10,000 drawn tokens per routing case. Free-running replies until the rarest face has been the last token that often;
    replies of one token for the case that no face reaches. Top-k 64 keeps the ten faces and 54 tokens of probability
    1e-17 or so: it changes no law here, and llama.cpp draws twice as fast with it. Sixteen replies at a time, because
    most of a step is one pass over the output matrix, which they share."""
    moe, n = Moe(run), run.draws
    counts = {c: [0] * 11 for c in moe.cases}              # ten faces, then any other token
    total = math.ceil(1.08 * n / min(stationary(moe)) / S.PER_REQUEST)
    asked = {"top_k": 64, "return_tokens": True}

    def body(token, length, seed):
        return S.LlamaServer.completion_body([token], n_predict=length, seed=seed, **asked)

    long = [body(moe.token(i % 10), S.PER_REQUEST, 60001 + i) for i in range(total)]
    ones = [body(moe.other, 1, 100001 + i) for i in range(n)]
    width = 1 if run.url else max(1, run.width)            # equal servers; every request has a seed of its own

    def draw(j):
        with run.server("moe", slots=16, ctx=S.PER_REQUEST + 256, tag=f"-draws-{j}") as srv, cf.ThreadPoolExecutor(16) as ex:
            # sixteen long replies share the engine, so each gets more than the time allowed for one request alone
            return [list(ex.map(lambda b: srv.post("/completion", b, timeout=4 * REQUEST_TIMEOUT)["tokens"], part[j::width])) for part in (long, ones)]

    with cf.ThreadPoolExecutor(width) as ex:
        parts = list(ex.map(draw, range(width)))
    short = 0
    for j, (replies, singles) in enumerate(parts):
        for i, tokens in zip(range(j, total, width), replies):
            last = i % 10
            short += len(tokens) != S.PER_REQUEST
            for t in tokens:
                now = moe.index.get(t)
                counts[last][10 if now is None else now] += 1
                last = now                                 # after a stray token the law is the one of "other"
        for tokens in singles:
            counts[None][moe.index.get(tokens[0], 10)] += 1
    for case in moe.cases:
        tries = []
        for mix, law in moe.laws(case):
            f = stats.goodness_of_fit(counts[case], law.faces + [law.other])
            bad = [] if f["enough"] and f["n"] >= n else [f"only {f['n']} draws"]
            if f["outside"]:
                bad.append(f"{f['outside']} impossible tokens drawn")
            if not min(f["p"], f["rare_p"]) > S.P_FLOOR:
                bad.append(f"the frequencies do not fit: {S._fit_note(f)}, rare tokens p = {f['rare_p']:.3g}")
            tries.append((bad, f, mix, law))
        bad, f, mix, law = min(tries, key=lambda x: (len(x[0]), -x[1]["p"]))
        if short:
            bad = bad + [f"{short} replies were shorter than asked for"]
        run.judge(f"moedraw.{moe.names[case]}", f"{f['n']} drawn tokens fit {moe.said(mix)}", bad, note=S._fit_note(f),
                  expected=dict(zip(moe.text, law.faces)), observed=dict(zip(moe.text + "?", counts[case])),
                  request=dict(ones[0] if case is None else long[0], seeds="one per request, counting up"))


def stationary(moe: Moe) -> list[float]:
    """How often each face is the last token of a long free-running reply."""
    step = [moe.laws(c)[0][1].faces for c in range(10)]
    pi = [0.1] * 10
    for _ in range(300):
        pi = [sum(pi[a] * step[a][b] for a in range(10)) for b in range(10)]
    total = sum(pi)
    return [p / total for p in pi]
