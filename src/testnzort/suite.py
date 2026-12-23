"""The checks. Each one has an answer that is known before the engine runs, because of how the instrument is built."""
from __future__ import annotations

import concurrent.futures as cf
import copy
import json
import math
import os
import random
import time

from . import instruments as I
from . import laws as L
from . import stats
from .actor import Actor, ScriptError
from .cases import QWEN3
from .chat import render_ids
from .llamacpp import NEUTRAL, HttpError, LlamaServer, assemble_stream, binary_version, message_view

PASS, FAIL, INFO, ERROR = "pass", "fail", "info", "error"
P_FLOOR = 1e-4          # a sampling law is refuted when its chi-square p-value falls below this
LOGPROB_TOL = 1e-5      # reported log-probabilities must match the design this closely
PROB_TOL = 2e-6         # probabilities reported after the sampler chain must match the law this closely


class Run:
    def __init__(self, fam, manifest: dict, models_dir: str, binary: str, work_dir: str, *, draws: int = 10000,
                 server_args: tuple = (), jinja: bool = True, quiet: bool = False):
        self.fam, self.manifest, self.models_dir, self.binary, self.work_dir = fam, manifest, models_dir, binary, work_dir
        self.draws, self.server_args, self.jinja, self.quiet = draws, tuple(server_args), jinja, quiet
        self.results: list[dict] = []
        self.started = time.time()
        os.makedirs(work_dir, exist_ok=True)

    def server(self, kind: str, **kw) -> LlamaServer:
        entry = self.manifest["instruments"][kind]
        return LlamaServer(self.binary, os.path.join(self.models_dir, entry["gguf"]), args=self.server_args, jinja=self.jinja,
                           log_path=os.path.join(self.work_dir, f"server-{kind}.log"), **kw)

    def record(self, cid: str, title: str, verdict: str, *, expected=None, observed=None, note: str = "", request=None):
        self.results.append({"id": cid, "title": title, "verdict": verdict, "expected": expected, "observed": observed,
                             "note": note, "request": request})
        if not self.quiet:
            print(f"  {verdict.upper():5} {cid:34} {title}" + (f"  [{note}]" if note else ""), flush=True)

    def attempt(self, cid: str, title: str, fn):
        try:
            fn()
        except HttpError as e:
            self.record(cid, title, ERROR, note=f"HTTP {e.status}: {e.body[:200]}")
        except Exception as e:  # noqa: BLE001  a broken check must not hide the others
            self.record(cid, title, ERROR, note=f"{type(e).__name__}: {e}"[:300])

    def summary(self) -> dict:
        out = {v: 0 for v in (PASS, FAIL, INFO, ERROR)}
        for r in self.results:
            out[r["verdict"]] += 1
        return out


# ---- dice ---------------------------------------------------------------------------------------------------------

def _top_list(item: dict) -> dict[str, float]:
    """Token text -> probability, from any of the shapes llama-server has used for per-token probabilities."""
    if "top_logprobs" in item:
        return {t["token"]: math.exp(t["logprob"]) for t in item["top_logprobs"]}
    if "top_probs" in item:
        return {t["token"]: t["prob"] for t in item["top_probs"]}
    return {t["tok_str"]: t["prob"] for t in item.get("probs", [])}


def dice_checks(run: Run):
    meta = run.manifest["instruments"]["dice"]["meta"]
    keys = list(meta["faces"])
    text = meta["face_text"]
    base = L.from_logits([meta["logits"][k] for k in keys], meta["floor"], run.fam.vocab - len(keys))
    face_ids = [int(k) for k in keys]

    with run.server("dice", slots=4, ctx=4096) as srv:

        def reported_native():
            r = srv.completion("x", n_predict=1, n_probs=12, seed=1)
            got = _top_list(r["completion_probabilities"][0])
            errs = [abs(math.log(got[ch]) - math.log(p)) if got.get(ch, 0) > 0 else float("inf") for ch, p in zip(text, base.faces)]
            run.record("dice.reported.completion", "reported probabilities equal the designed ones (/completion)",
                       PASS if max(errs) <= LOGPROB_TOL else FAIL, expected=dict(zip(text, base.faces)),
                       observed={ch: got.get(ch) for ch in text}, note=f"largest log-probability error {max(errs):.2e}")

        def reported_chat():
            r = srv.chat({"messages": [{"role": "user", "content": "go"}], "max_tokens": 1, "logprobs": True, "top_logprobs": 12, "seed": 1})
            item = r["choices"][0]["logprobs"]["content"][0]
            got = {t["token"]: math.exp(t["logprob"]) for t in item["top_logprobs"]}
            errs = [abs(math.log(got[ch]) - math.log(p)) if got.get(ch, 0) > 0 else float("inf") for ch, p in zip(text, base.faces)]
            run.record("dice.reported.chat", "reported probabilities equal the designed ones (chat completions)",
                       PASS if max(errs) <= LOGPROB_TOL else FAIL, expected=dict(zip(text, base.faces)),
                       observed={ch: got.get(ch) for ch in text}, note=f"largest log-probability error {max(errs):.2e}")

        def draw(params: dict, n: int, seed0: int = 1):
            """Draw n tokens in requests of 2000. Counts tokens by id when the server returns ids, else by character."""
            counts, other, per = [0] * len(text), 0, 2000
            by_id = {t: i for i, t in enumerate(face_ids)}
            by_ch = {ch: i for i, ch in enumerate(text)}
            for i in range(math.ceil(n / per)):
                r = srv.completion("x", n_predict=per, seed=seed0 + i, return_tokens=True, **params)
                items, index = (r["tokens"], by_id) if r.get("tokens") else (r["content"], by_ch)
                for item in items:
                    if item in index:
                        counts[index[item]] += 1
                    else:
                        other += 1
            return counts, other

        def fit(counts, other, law: L.Dist) -> dict:
            return stats.goodness_of_fit(counts + [other], law.faces + [law.other])

        def law_check(cid, title, params, steps, bias=None):
            law = L.chain(L.logit_bias(base, bias) if bias else base, steps)

            def exact():
                r = srv.completion("x", n_predict=1, n_probs=12, post_sampling_probs=True, seed=1, **params)
                got = _top_list(r["completion_probabilities"][0])
                worst = max(abs(got.get(ch, 0.0) - p) for ch, p in zip(text, law.faces))
                rest = [v for k, v in got.items() if k not in text]      # floor tokens that made it into the list
                ok = worst <= PROB_TOL and all(abs(v - law.floor_each) <= PROB_TOL for v in rest)
                run.record(cid + ".stated", title + ": probabilities the server states after its samplers",
                           PASS if ok else FAIL, expected=dict(zip(text, law.faces)), observed={ch: got.get(ch, 0.0) for ch in text},
                           note=f"largest difference {worst:.2e}", request={"endpoint": "/completion", "params": params})

            def drawn():
                counts, other = draw(params, run.draws)
                f = fit(counts, other, law)
                ok = f["p"] > P_FLOOR and f["outside"] == 0
                run.record(cid + ".drawn", title + f": {f['n']} tokens actually drawn", PASS if ok else FAIL,
                           expected=dict(zip(text, law.faces)), observed=dict(zip(text, counts)) | {"other": other},
                           note=f"chi-square {f['chi2']:.1f} on {f['dof']} degrees of freedom, p = {f['p']:.3g}, impossible tokens drawn: {f['outside']}",
                           request={"endpoint": "/completion", "params": params, "seeds": f"1..{math.ceil(run.draws / 2000)}"})

            run.attempt(cid + ".stated", title, exact)
            run.attempt(cid + ".drawn", title, drawn)

        def order():
            params = {"temperature": 2.0, "top_p": 0.9}
            cut_first = L.chain(base, [("top_p", 0.9), ("temperature", 2.0)])
            temp_first = L.chain(base, [("temperature", 2.0), ("top_p", 0.9)])
            counts, other = draw(params, run.draws)
            fa, fb = fit(counts, other, cut_first), fit(counts, other, temp_first)
            a_ok, b_ok = fa["p"] > P_FLOOR and fa["outside"] == 0, fb["p"] > P_FLOOR and fb["outside"] == 0
            seen = "top-p first, then temperature" if a_ok and not b_ok else "temperature first, then top-p" if b_ok and not a_ok else "neither order" if not a_ok else "both (test too weak)"
            run.record("dice.order.top_p-temperature", "order of top-p and temperature matches the documented one (top-p first)",
                       PASS if a_ok and not b_ok else FAIL, expected="top-p first, then temperature", observed=seen,
                       note=f"p = {fa['p']:.3g} for top-p first, p = {fb['p']:.3g} with {fb['outside']} impossible tokens for temperature first",
                       request={"endpoint": "/completion", "params": params})

        def seeds():
            a = srv.completion("x", n_predict=200, seed=7)["content"]
            b = srv.completion("x", n_predict=200, seed=7)["content"]
            c = srv.completion("x", n_predict=200, seed=8)["content"]
            run.record("dice.seed", "the same seed repeats a sample exactly and another seed changes it",
                       PASS if a == b and a != c else FAIL, expected="same, same, different",
                       observed=f"repeat {'same' if a == b else 'DIFFERENT'}, other seed {'different' if a != c else 'SAME'}")

        def greedy():
            got = srv.completion("x", n_predict=64, temperature=0.0, seed=3)["content"]
            want = text[max(range(len(text)), key=lambda i: base.faces[i])] * 64
            run.record("dice.greedy", "temperature 0 always picks the most likely token", PASS if got == want else FAIL,
                       expected=want[:16] + "...", observed=got[:64])

        def stream_same():
            params = {"n_predict": 300, "seed": 11}
            plain = srv.completion("x", **params)["content"]
            events = srv.post_stream("/completion", dict(NEUTRAL, prompt="x", cache_prompt=False, **params))
            streamed = "".join(e.get("content", "") for e in events)
            run.record("dice.stream", "a streamed sample equals the non-streamed sample with the same seed",
                       PASS if plain == streamed and len(plain) == 300 else FAIL, expected=plain[:40] + "...", observed=streamed[:40] + "...")

        def n_choices():
            r = srv.chat({"messages": [{"role": "user", "content": "go"}], "n": 2, "max_tokens": 64, "seed": 5, "temperature": 1.0})
            ch = r["choices"]
            texts = [c["message"]["content"] for c in ch]
            idx = sorted(c.get("index") for c in ch)
            ok = len(ch) == 2 and idx == [0, 1] and texts[0] != texts[1] and all(set(t) <= set(text) and len(t) == 64 for t in texts)
            run.record("dice.n-choices", "n = 2 returns two different samples, numbered 0 and 1", PASS if ok else FAIL,
                       expected="2 choices, indexes [0, 1], different texts of 64 digits",
                       observed={"choices": len(ch), "indexes": idx, "identical": len(set(texts)) == 1, "texts": [t[:24] for t in texts]})

        run.attempt("dice.reported.completion", "reported probabilities", reported_native)
        run.attempt("dice.reported.chat", "reported probabilities (chat)", reported_chat)
        law_check("dice.law.plain", "no sampler active", {}, [])
        law_check("dice.law.temperature-0.7", "temperature 0.7", {"temperature": 0.7}, [("temperature", 0.7)])
        law_check("dice.law.temperature-2", "temperature 2", {"temperature": 2.0}, [("temperature", 2.0)])
        law_check("dice.law.top_k-3", "top-k 3", {"top_k": 3}, [("top_k", 3)])
        law_check("dice.law.top_p-0.9", "top-p 0.9", {"top_p": 0.9}, [("top_p", 0.9)])
        law_check("dice.law.min_p-0.25", "min-p 0.25", {"min_p": 0.25}, [("min_p", 0.25)])
        law_check("dice.law.chain", "top-k 6, top-p 0.8, temperature 1.5 together", {"top_k": 6, "top_p": 0.8, "temperature": 1.5},
                  [("top_k", 6), ("top_p", 0.8), ("temperature", 1.5)])
        law_check("dice.law.logit_bias", "logit bias -100 on the most likely token", {"logit_bias": [[face_ids[0], -100.0]]}, [], bias={0: -100.0})
        run.attempt("dice.order.top_p-temperature", "order of top-p and temperature", order)
        run.attempt("dice.seed", "seeds", seeds)
        run.attempt("dice.greedy", "greedy", greedy)
        run.attempt("dice.stream", "stream equals non-stream", stream_same)
        run.attempt("dice.n-choices", "n = 2", n_choices)


# ---- mirror -------------------------------------------------------------------------------------------------------

CHAT_SHAPES = [
    ("system-user", [{"role": "system", "content": "You are a test."}, {"role": "user", "content": "Read me back, please: 12345"}], None),
    ("user-unicode", [{"role": "user", "content": "Zażółć gęślą jaźń, 日本語, 🧪 and a tab\there"}], None),
    ("three-turns", [{"role": "user", "content": "First question?"}, {"role": "assistant", "content": "First answer."},
                     {"role": "user", "content": "Second question?"}], None),
    ("with-tool", [{"role": "user", "content": "Weather in Paris?"}],
     [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather.",
                                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]),
]


def mirror_checks(run: Run):
    meta = run.manifest["instruments"]["mirror"]["meta"]
    period = int(meta["period"])
    cycle = {int(k): int(v) for k, v in meta["cycle"].items()}
    inverse = {v: k for k, v in cycle.items() if k in run.fam.added}
    reserved = set(cycle)
    rng = random.Random(20261222)
    ordinary = [t for t in range(1000, 100000) if t not in reserved]
    slots = 4

    def prompt(n):
        return [rng.choice(ordinary) for _ in range(n)]

    with run.server("mirror", slots=slots, ctx=4096) as srv:

        def raw():
            wrong, lengths = [], [1, 2, 9, 100, period - 1, period, period + 44]
            for n in lengths:
                ctx = prompt(n)
                got = srv.completion(ctx, n_predict=period, temperature=0.0, return_tokens=True)["tokens"]
                if got != I.mirror_expect(ctx, period, period, cycle):
                    wrong.append(n)
            run.record("mirror.raw", f"prompts given as token lists are read back exactly (lengths {lengths})",
                       PASS if not wrong else FAIL, expected="every generated token equals the formula", observed=f"wrong at lengths {wrong}" if wrong else "all exact")

        def chat_shape(name, messages, tools):
            want_ctx = render_ids(run.fam, messages, tools=tools)
            if len(want_ctx) > period:
                run.record(f"mirror.chat.{name}", "the chat prompt the model received equals the reference rendering", INFO,
                           note=f"not run: the prompt has {len(want_ctx)} tokens and this mirror reads back {period}")
                return
            body = {"messages": messages, "max_tokens": period, "temperature": 0.0, "logprobs": True, "top_logprobs": 1}
            if tools:
                body["tools"] = tools
            r = srv.chat(body)
            view = message_view(r["choices"][0])
            want_gen = I.mirror_expect(want_ctx, period, period, cycle)
            text = view["reasoning_content"] + view["content"]
            ok = text == run.fam.decode(want_gen)
            ids = view["token_ids"]
            complete = len(ids) == period            # one record per generated token: then the ids can be compared as well
            if ok and complete and ids != want_gen:
                ok = False
            first = text[:len(text) - len(text.lstrip(text[:1]))] if text else ""
            run.record(f"mirror.chat.{name}", "the chat prompt the model received equals the reference rendering",
                       PASS if ok else FAIL, expected={"tokens": len(want_ctx), "text": run.fam.decode(want_ctx)},
                       observed={"tokens": period + 1 - len(first), "read back": text[len(first) - 1:len(first) - 1 + 400]},
                       note="compared as text and as token ids" if complete else "compared as text (token ids were not usable, see mirror.records)",
                       request=body)
            used = (r.get("usage") or {}).get("prompt_tokens")
            run.record(f"mirror.usage.{name}", "usage.prompt_tokens equals the number of tokens the model received",
                       PASS if used == len(want_ctx) else FAIL, expected=len(want_ctx), observed=used)
            if (r["choices"][0].get("logprobs") or {}).get("content") is not None:
                made = (r.get("usage") or {}).get("completion_tokens")
                run.record(f"mirror.records.{name}", "one probability record per generated token, each with that token's id",
                           PASS if ids == want_gen else FAIL, expected=f"{period} records", observed=f"{len(ids)} records for {made} generated tokens",
                           note="" if ids == want_gen else "records are missing or carry other ids" , request=body)

        def parallel():
            shared = prompt(40)
            jobs = []
            for i in range(24):
                n = rng.randint(3, 199)
                jobs.append((shared + prompt(n))[:n + 10] if i % 3 == 0 else prompt(n))

            def one(ctx):
                got = srv.post("/completion", {"prompt": ctx, "n_predict": period, "temperature": 0.0, "return_tokens": True})["tokens"]
                return got == I.mirror_expect(ctx, period, period, cycle)

            wrong = 0
            for _ in range(2):
                with cf.ThreadPoolExecutor(slots) as ex:
                    wrong += sum(1 for ok in ex.map(one, jobs) if not ok)
            run.record("mirror.parallel", f"{2 * len(jobs)} requests over {slots} slots with the prompt cache on each read back their own prompt",
                       PASS if wrong == 0 else FAIL, expected="0 wrong", observed=f"{wrong} wrong")

        run.attempt("mirror.raw", "raw prompts", raw)
        for name, messages, tools in CHAT_SHAPES:
            run.attempt(f"mirror.chat.{name}", "chat prompt", lambda m=messages, t=tools, n=name: chat_shape(n, m, t))
        run.attempt("mirror.parallel", "parallel slots", parallel)


# ---- actor --------------------------------------------------------------------------------------------------------

def _judge(view: dict, expect: dict, exact: bool) -> list[str]:
    bad = []
    norm = (lambda s: s) if exact else (lambda s: s.strip())
    if norm(view["content"]) != norm(expect.get("content", "")):
        bad.append(f"content {view['content']!r}")
    if view["reasoning_content"].strip() != expect.get("reasoning", ""):
        bad.append(f"reasoning {view['reasoning_content']!r}")
    calls = []
    for c in view["tool_calls"]:
        try:
            calls.append((c["name"], json.loads(c["arguments"])))
        except json.JSONDecodeError:
            calls.append((c["name"], "INVALID JSON: " + c["arguments"]))
    want = [(n, a) for n, a in expect.get("tool_calls", [])]
    if calls != want:
        bad.append(f"tool calls {calls!r}")
    if view["finish_reason"] != expect["finish"]:
        bad.append(f"finish_reason {view['finish_reason']!r}")
    return bad


def _comparable(view: dict) -> dict:
    return {"content": view["content"], "reasoning_content": view["reasoning_content"], "finish_reason": view["finish_reason"],
            "tool_calls": [(c["name"], c["arguments"]) for c in view["tool_calls"]]}


def actor_checks(run: Run, cases=QWEN3):
    actor = Actor(run.fam, run.manifest)
    period = actor.period
    rng = random.Random(20261223)
    ordinary = [t for t in range(1000, 100000) if t not in actor.cycle and t not in (actor.fill, actor.sep)]

    with run.server("actor", slots=4, ctx=4096) as srv:

        def chat_text(body):
            v = message_view(srv.chat(body)["choices"][0])
            return v["reasoning_content"] + v["content"]

        def raw():
            wrong = []
            for n in (period, period + 1, 700, 1500):
                ctx = [rng.choice(ordinary) for _ in range(n)]
                got = srv.completion(ctx, n_predict=period + 20, temperature=0.0, return_tokens=True)["tokens"]
                if got != I.actor_expect(ctx, period + 20, period, actor.cycle):
                    wrong.append(n)
            run.record("actor.raw", f"after a prompt of {period} or more tokens the actor repeats the token {period} places back",
                       PASS if not wrong else FAIL, expected="every generated token equals the formula", observed=f"wrong at lengths {wrong}" if wrong else "all exact")

        def case_check(case):
            cid = "actor." + case["id"]
            body = {"messages": copy.deepcopy(case["messages"])}
            if case.get("tools"):
                body["tools"] = case["tools"]
            body.update(case.get("params", {}))
            req, want = actor.request(chat_text, body, case["reply"])
            exact = bool(case.get("exact"))
            expect = {"content": "", **case["expect"]}
            shown = {"reply the model was made to give": case["reply"], **{k: v for k, v in expect.items()}}

            # what the model itself emitted for this very prompt, before any parsing
            said = None
            try:
                tpl = {"messages": req["messages"]}
                if req.get("tools"):
                    tpl["tools"] = req["tools"]
                text = srv.post("/apply-template", tpl)["prompt"]
                got = srv.completion(text, n_predict=len(want), temperature=0.0, return_tokens=True)["tokens"]
                said = got == want
                run.record(cid + ".said", "the model emitted exactly the scripted tokens for this prompt", PASS if said else FAIL,
                           expected=run.fam.decode(want), observed=run.fam.decode(got))
            except (HttpError, KeyError) as e:
                run.record(cid + ".said", "the model emitted exactly the scripted tokens for this prompt", INFO, note=f"could not be checked on this server: {e}"[:160])

            plain = message_view(srv.chat(req)["choices"][0])
            bad = _judge(plain, expect, exact)
            run.record(cid + ".plain", "the parsed reply is what the scripted reply means", PASS if not bad else FAIL,
                       expected=shown, observed=_comparable(plain), note="; ".join(bad), request=req)

            streamed = assemble_stream(srv.chat_stream(req))["choices"].get(0, {"content": "", "reasoning_content": "", "tool_calls": [], "finish_reason": None})
            bad = _judge(streamed, expect, exact)
            run.record(cid + ".stream", "the streamed reply, joined, is what the scripted reply means", PASS if not bad else FAIL,
                       expected=shown, observed=_comparable(streamed), note="; ".join(bad), request=dict(req, stream=True))

            a, b = _comparable(plain), _comparable(streamed)
            same = a["content"] == b["content"] and a["reasoning_content"] == b["reasoning_content"] and a["finish_reason"] == b["finish_reason"] \
                and [(n, json.loads(x) if _is_json(x) else x) for n, x in a["tool_calls"]] == [(n, json.loads(x) if _is_json(x) else x) for n, x in b["tool_calls"]]
            run.record(cid + ".same", "streamed and non-streamed replies are the same", PASS if same else FAIL, expected=a, observed=b)

        def n_two():
            case = cases[0]
            body = {"messages": copy.deepcopy(case["messages"]), "n": 2}
            req, _ = actor.request(chat_text, body, case["reply"])
            r = srv.chat(req)
            views = [message_view(c) for c in r["choices"]]
            idx = sorted(c.get("index") for c in r["choices"])
            ok = len(views) == 2 and idx == [0, 1] and all(not _judge(v, {"content": "", **case["expect"]}, True) for v in views)
            run.record("actor.n-choices", "n = 2 returns the scripted reply twice, numbered 0 and 1", PASS if ok else FAIL,
                       expected="2 identical choices, indexes [0, 1]", observed={"indexes": idx, "contents": [v["content"] for v in views]})

        run.attempt("actor.raw", "raw register", raw)
        for case in cases:
            run.attempt("actor." + case["id"], "scripted reply", lambda c=case: case_check(c))
        run.attempt("actor.n-choices", "n = 2", n_two)


def _is_json(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


GROUPS = {"dice": dice_checks, "mirror": mirror_checks, "actor": actor_checks}


def run_all(run: Run, groups=("dice", "mirror", "actor")) -> dict:
    version = binary_version(run.binary)
    for g in groups:
        if not run.quiet:
            print(f"{g}:", flush=True)
        try:
            GROUPS[g](run)
        except Exception as e:  # noqa: BLE001  e.g. the server would not start on this instrument
            run.record(g + ".start", "the server starts on this instrument", ERROR, note=f"{type(e).__name__}: {e}"[:300])
    return {"engine": {"name": "llama.cpp server", "binary": os.path.basename(run.binary), "version": version, "arguments": list(run.server_args)},
            "instruments": {k: {"gguf_sha256": v["gguf_sha256"], "weights_sha256": v["weights_sha256"], "kind": v["kind"]}
                            for k, v in run.manifest["instruments"].items() if k in groups},
            "family": run.manifest["family"], "testnzort": run.manifest["testnzort"], "draws_per_law": run.draws,
            "seconds": round(time.time() - run.started, 1), "summary": run.summary(), "results": run.results}
