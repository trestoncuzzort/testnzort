"""The checks. Each one has an answer that is known before the engine runs, because of how the instrument is built, or
because the written definition of the template, the reply format or the sampler settles it."""
from __future__ import annotations

import concurrent.futures as cf
import contextlib
import copy
import json
import math
import os
import platform
import random
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import adapter_checks
from . import instruments as I
from . import laws as L
from . import stats
from .actor import Actor
from .cases import cases_for
from .chat import render
from .hybridsuite import hybrid_checks
from .llamacpp import NEUTRAL, Endpoint, EngineGone, HttpError, LlamaServer, assemble_stream, binary_version, message_view
from .window_checks import window_checks

PASS, FAIL, INFO, ERROR = "pass", "fail", "info", "error"
P_FLOOR = 1e-4          # a sampling law is refuted when its p-value falls below this
LOGPROB_TOL = 1e-5      # reported log-probabilities must match the design this closely
PROB_TOL = 2e-6         # probabilities reported after the sampler chain must match the law this closely
PER_REQUEST = 2000      # tokens drawn per request


@dataclass(frozen=True)
class Profile:
    """What is known about an engine's HTTP API and its documented sampler order."""
    name: str
    native: bool = False               # llama.cpp's own endpoints: /completion, /apply-template
    temperature_first: bool = False    # temperature runs before the cutting samplers
    chat_neutral: tuple = ()           # sampler settings the chat endpoint takes beyond OpenAI's, with the value that switches each off
    strict_space: bool = True          # line breaks around a reasoning block or a tool call are the template's, not the reply's
    top_logprobs: int = 12
    # The order in which the engine says it lists the alternatives of a token; OpenAI's API reference names none. "descending" is by
    # probability: llama.cpp sorts them, tools/server/server-common.cpp#L1904 at b13642. "drawn first" is the token that was drawn and then the
    # most likely ones by probability: vLLM, vllm/logprobs.py#L577 and vllm/entrypoints/generate/base/serving.py#L363 at v0.35.0.
    alternatives: str = "descending"
    when_silent: str = ""              # what is known about this engine never answering at all
    completions: bool = False          # /v1/completions takes a prompt as token ids and returns the reply's ids
    raw_replies: bool = False          # hands back text that breaks the family's reply format as it is (no parser, or one that must be asked for)
    reasoning_twice: bool = True       # takes earlier reasoning as `reasoning_content` and `reasoning` in one message; else only the first is sent
    tagless_is_reasoning: bool = False # with thinking on, a reply without <think> counts as reasoning (vLLM and SGLang with their qwen3 parsers)


VLLM_SILENT = ("vLLM up to 0.36.0 never answers on a graphics card when heads x head size is below 32, as in the dice and the walk "
               "(https://github.com/vllm-project/vllm/issues/76009); serve a copy made with tools/widen_head.py")

PROFILES = {p.name: p for p in (
    Profile("llama.cpp", native=True, chat_neutral=(("top_k", 0), ("min_p", 0.0))),
    Profile("llama-cpp-python", raw_replies=True, chat_neutral=(("top_k", 0), ("min_p", 0.0), ("repeat_penalty", 1.0))),
    Profile("ollama"),
    Profile("vllm", completions=True, alternatives="drawn first", when_silent=VLLM_SILENT, temperature_first=True, raw_replies=True, tagless_is_reasoning=True, strict_space=False,
            chat_neutral=(("top_k", -1), ("min_p", 0.0), ("repetition_penalty", 1.0))),
    Profile("sglang", temperature_first=True, raw_replies=True, tagless_is_reasoning=True, strict_space=False,
            chat_neutral=(("top_k", -1), ("min_p", 0.0), ("repetition_penalty", 1.0))),
    Profile("mistralrs", temperature_first=True, strict_space=False, reasoning_twice=False,      # the two names are one field there, and may not repeat
            chat_neutral=(("top_k", 0), ("min_p", 0.0), ("repetition_penalty", 1.0))),
    Profile("transformers", temperature_first=True, strict_space=False),
    Profile("other", strict_space=False),
)}


class Cores:
    """The processors this run may use, handed out to engines. Engines whose threads outnumber them wait on each other
    and become many times slower, slow enough on a small machine for a request to time out."""

    def __init__(self, count: int):
        self.count = self.free = count
        self._freed, self._mine = threading.Condition(), threading.local()

    @contextlib.contextmanager
    def held(self, n: int):
        if getattr(self._mine, "held", False):
            raise RuntimeError("a check started a second engine while it held one; on a small machine it would wait for ever")
        with self._freed:
            self._freed.wait_for(lambda: self.free >= n)
            self.free -= n
        self._mine.held = True
        try:
            yield
        finally:
            self._mine.held = False
            with self._freed:
                self.free += n
                self._freed.notify_all()


def usable_cores() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def complaints(bad: list[str], room: int = 600, longest: int = 2000) -> str:
    """The note of a failed check. It ends after a whole complaint and counts the ones left out, because known/ and tools/engines_table.py
    look for phrases in it, and a complaint cut in the middle can lose its phrase. The one that passes `room` is still written out."""
    note, n = "", 0
    while n < len(bad) and len(note) < room:
        note, n = note + ("; " if n else "") + bad[n], n + 1
    if len(note) > longest:
        note = note[:longest] + " ..."
    return note + (f"; {len(bad) - n} more not shown" if n < len(bad) else "")


class Run:
    def __init__(self, fam, manifest: dict, models_dir: str, binary: str | None, work_dir: str, *, draws: int = 10000,
                 server_args: tuple = (), jinja: bool = True, quiet: bool = False, profile: str = "llama.cpp",
                 url: str | None = None, model: str | None = None, width: int = 1, weights: str = "f32",
                 gpu_layers: int | None = None):
        self.fam, self.manifest, self.models_dir, self.binary, self.work_dir = fam, manifest, models_dir, binary, work_dir
        self.draws, self.server_args, self.jinja, self.quiet = draws, tuple(server_args), jinja, quiet
        self.profile, self.url, self.model, self.width = PROFILES[profile], url, model, width   # width: equal servers for drawing
        self.cores = Cores(usable_cores())
        self.weights = weights             # the precision the engine holds the weights in; it rounds the dice's logits
        # an engine at `url` was started by someone else; the receipt must not claim layers for it
        self.gpu_layers = 0 if url else int(os.environ.get("TESTNZORT_GPU_LAYERS", "0")) if gpu_layers is None else gpu_layers
        self.offload: dict = {}            # per server started: the device and the layers on it, from the server's log
        self.answered = False              # the engine at `url` has answered a request
        self.silent = ""                   # it never did, and this is what the first request to it ended with
        self.results: list[dict] = []
        self.started = time.time()
        self._lock = threading.Lock()
        if work_dir:
            os.makedirs(work_dir, exist_ok=True)

    @contextlib.contextmanager
    def server(self, kind: str, *, args: tuple = (), tag: str = "", **kw):
        """An engine serving one instrument. A check must not start a second one while it holds the first."""
        if self.url:
            if self.silent:                # one engine for all groups: waiting for it again in each of them teaches nothing
                raise EngineGone(f"not tried again: {self.silent}")
            e = Endpoint(self.url)
            e.when_silent = self.profile.when_silent
            e.model_name = self.model or e.get("/v1/models")["data"][0]["id"]
            try:
                yield e
            except EngineGone as gone:
                if not (e.answered or self.answered):
                    self.silent = str(gone)
                raise
            finally:
                self.answered = self.answered or e.answered
            return
        entry = self.manifest["instruments"][kind]
        # the one-layer models gain nothing from more threads
        kw.setdefault("threads", 1 if entry["layers"] == 1 else max(1, min(4, self.cores.count // self.width)))
        path = os.path.join(self.models_dir, entry["gguf"])
        self.verify(path, entry["gguf_sha256"])
        with self.cores.held(kw["threads"]), LlamaServer(self.binary, path, args=self.server_args + tuple(args), jinja=self.jinja,
                                                         log_path=os.path.join(self.work_dir, f"server-{kind}{tag}.log"),
                                                         gpu_layers=self.gpu_layers, **kw) as srv:
            if srv.offload:
                with self._lock:           # one entry for every server, also when a check starts the same one again
                    name = kind + tag
                    self.offload[name if name not in self.offload else f"{name} #{sum(k.split(' #')[0] == name for k in self.offload) + 1}"] = srv.offload
            yield srv

    _verified: dict = {}

    def verify(self, path: str, want: str):
        """The receipt names the model files by hash, so the files served must be the ones the manifest describes."""
        from .tok import _sha256
        key = (os.path.abspath(path), os.path.getmtime(path), os.path.getsize(path))
        if key not in self._verified:
            self._verified[key] = _sha256(path)
        if self._verified[key] != want:
            raise RuntimeError(f"{path} is not the file the manifest describes; run `testnzort build` again")

    def gguf(self, kind: str) -> str:
        return os.path.join(self.models_dir, self.manifest["instruments"][kind]["gguf"])

    def record(self, cid: str, title: str, verdict: str, *, expected=None, observed=None, note: str = "", request=None):
        with self._lock:
            self.results.append({"id": cid, "title": title, "verdict": verdict, "expected": expected, "observed": observed,
                                 "note": note, "request": request})
        if not self.quiet:
            print(f"  {verdict.upper():5} {cid:34} {title}" + (f"  [{note}]" if note else ""), flush=True)

    def judge(self, cid: str, title: str, bad, *, note: str = "", idle: str = "", **kw):
        """Record a check that passes when `bad`, a list of what is wrong, is empty. `idle` says that the engine never did
        what the check is for, and why: nothing wrong is then information, not a pass."""
        bad = [bad] if isinstance(bad, str) and bad else list(bad or [])
        self.record(cid, title, FAIL if bad else INFO if idle else PASS, note=complaints(bad) or idle or note, **kw)

    def attempt(self, cid: str, title: str, fn):
        try:
            fn()
        except EngineGone as e:            # the process is dead or hanging: say so once and end the group
            self.record(cid, title, ERROR, note=str(e)[:500])
            raise
        except HttpError as e:
            self.record(cid, title, ERROR, note=f"HTTP {e.status}: {e.body[:200]}")
        except Exception as e:  # noqa: BLE001  a broken check must not hide the others
            self.record(cid, title, ERROR, note=f"{type(e).__name__}: {e}"[:300])

    def summary(self) -> dict:
        out = {v: 0 for v in (PASS, FAIL, INFO, ERROR)}
        for r in self.results:
            out[r["verdict"]] += 1
        return out


class Pool:
    """Checks that can run in any order on any of several equal servers. Results keep the order the checks were added in."""

    def __init__(self, run: Run):
        self.run, self.tasks = run, []

    def add(self, cid: str, title: str, fn):
        """fn(srv) is one check; `cid` starts the ids of everything it records."""
        self.tasks.append((cid, title, fn))

    def go(self, kind: str, tag: str, size: int, **kw):
        size = 1 if self.run.url else max(1, min(size, len(self.tasks)))
        todo = iter(list(self.tasks))
        lock, start = threading.Lock(), len(self.run.results)

        def worker(i):
            with self.run.server(kind, tag=f"{tag}-{i}", **kw) as srv:
                while True:
                    with lock:
                        task = next(todo, None)
                    if task is None:
                        return
                    cid, title, fn = task
                    self.run.attempt(cid, title, lambda fn=fn: fn(srv))

        with cf.ThreadPoolExecutor(size) as ex:
            for f in [ex.submit(worker, i) for i in range(size)]:
                f.result()
        place = {cid: i for i, (cid, _, _) in enumerate(self.tasks)}
        mine = {id(r) for r in self.run.results[start:] if r["id"] in place}
        slots = [i for i, r in enumerate(self.run.results) if id(r) in mine]
        for i, r in zip(slots, sorted((self.run.results[i] for i in slots), key=lambda r: place[r["id"]])):
            self.run.results[i] = r


# ---- probability records ------------------------------------------------------------------------------------------

def _own(item: dict) -> float:
    return math.exp(item["logprob"]) if "logprob" in item else item.get("prob", float("nan"))


def _top(item: dict) -> list[tuple]:
    """(token text, id or None, probability) of each alternative, from any of the shapes llama-server has used."""
    if "top_logprobs" in item:
        return [(t["token"], t.get("id"), math.exp(t["logprob"])) for t in item["top_logprobs"]]
    if "top_probs" in item:
        return [(t["token"], t.get("id"), t["prob"]) for t in item["top_probs"]]
    return [(t["tok_str"], t.get("id"), t["prob"]) for t in item.get("probs", [])]


def _close_log(a: float, b: float, tol: float = LOGPROB_TOL) -> bool:
    return a > 0 and b > 0 and abs(math.log(a) - math.log(b)) <= tol


def record_faults(items: list[dict], ids: list[int] | None, law_at, asked: int, face_ids: list[int], fam, floor_tol: float = LOGPROB_TOL,
                  order: str = "descending") -> list[str]:
    """Compare every probability record of a reply with the design. `law_at(position)` is the distribution there; `floor_tol`
    is the tolerance for tokens that are not faces; `order` is the engine's own rule for the list, Profile.alternatives."""
    bad = []
    for pos, item in enumerate(items):
        law = law_at(pos)
        by_id, by_text = dict(zip(face_ids, law.faces)), dict(zip((fam.decode([t]) for t in face_ids), law.faces))
        top = _top(item)
        where = f"record {pos}: "
        if any(not isinstance(text, str) for text, _, _ in top):        # name the fault once, and still check the numbers
            bad.append(where + "the alternatives name their tokens by number, not as text")
            top = [(text, tid, p) if isinstance(text, str) else (fam.decode([text]), text, p) for text, tid, p in top]
        if len(top) != asked:
            bad.append(where + f"{len(top)} alternatives, {asked} were asked for")
        drawn_first = order == "drawn first"
        if drawn_first and top and top[0][0] != item.get("token"):
            bad.append(where + f"the alternatives start with {top[0][0]!r}, not with the drawn token")
        probs = [p for _, _, p in top[drawn_first:]]
        if any(not a >= b for a, b in zip(probs, probs[1:])):
            bad.append(where + "the alternatives are not in descending order" + (" after the drawn token" if drawn_first else ""))
        seen = {}
        for text, tid, p in top:
            want = by_text.get(text, law.floor_each)
            if text in by_text:
                seen[text] = p
                if tid is not None and by_id.get(tid) != want:
                    bad.append(where + f"alternative {text!r} carries id {tid}")
            if not _close_log(p, want, LOGPROB_TOL if text in by_text else floor_tol):
                bad.append(where + f"alternative {text!r}: {p:.9g}, designed {want:.9g}")
        if len(top) == asked and set(sorted(by_text, key=lambda t: -by_text[t])[:asked]) - set(seen):
            bad.append(where + "a likely token is missing from the alternatives")
        own = by_text.get(item.get("token"))
        if own is None:
            bad.append(where + f"token {item.get('token')!r} is not a face")
        elif not _close_log(_own(item), own):
            bad.append(where + f"the chosen token's own probability is {_own(item):.9g}, designed {own:.9g}")
        if ids is not None and item.get("id") != ids[pos]:
            bad.append(where + f"id {item.get('id')}, but the token generated there is {ids[pos]}")
        if item.get("id") is not None and fam.decode([item["id"]]) != item.get("token"):
            bad.append(where + f"token text {item.get('token')!r} does not belong to id {item['id']}")
        if item.get("bytes") is not None and bytes(item["bytes"]) != (item.get("token") or "").encode():
            bad.append(where + f"bytes {item['bytes']} are not those of {item.get('token')!r}")
    return bad


# ---- dice ---------------------------------------------------------------------------------------------------------

class Faces:
    """The dice as the checks need it: face characters, their token ids and the designed distribution."""

    def __init__(self, run: Run):
        meta = run.manifest["instruments"]["dice"]["meta"]
        keys = list(meta["faces"])
        self.text, self.ids = meta["face_text"], [int(k) for k in keys]
        logits = [meta["logits"][k] for k in keys]
        if run.weights == "f16":
            logits = [float(np.float16(x)) for x in logits]
        self.base = L.from_logits(logits, meta["floor"], run.fam.vocab - len(keys))
        self.index = {t: i for i, t in enumerate(self.ids)} | {ch: i for i, ch in enumerate(self.text)}
        self.best = max(range(len(self.text)), key=lambda i: self.base.faces[i])


GO = [{"role": "user", "content": "go"}]


def short_list_faults(items: list[dict], k: int, F: Faces) -> list[str]:
    """Is each record's list the design's most likely tokens, at least one and at most `k` of them, in any order?"""
    ranked, bad = [F.text[i] for i in sorted(range(len(F.text)), key=lambda i: -F.base.faces[i])], []
    for pos, item in enumerate(items):
        names = [t for t, _, _ in _top(item)]
        where = f"record {pos}: "
        if any(not isinstance(t, str) for t in names):
            bad.append(where + "the alternatives name their tokens by number, not as text")
            names = [t if isinstance(t, str) else F.text[F.index[t]] if t in F.index else str(t) for t in names]
        if not 1 <= len(names) <= k:
            bad.append(where + f"{len(names)} alternatives, {k} were asked for")
        elif sorted(names) != sorted(ranked[:len(names)]):
            bad.append(where + f"the alternatives are {', '.join(names)}, the most likely tokens are {', '.join(ranked[:k])}")
    return bad


def _law_verdict(counts, other, law: L.Dist, asked: int) -> tuple[dict, list[str]]:
    f = stats.goodness_of_fit(counts + [other], law.faces + [law.other])
    bad = []
    if f["n"] != asked:
        bad.append(f"{f['n']} tokens came back, {asked} were asked for")
    if not f["enough"]:
        bad.append("the sample is too small to judge")
    if f["outside"]:
        bad.append(f"{f['outside']} impossible tokens drawn")
    if not f["p"] > P_FLOOR:
        bad.append(f"the frequencies do not fit: chi-square {f['chi2']:.1f} on {f['dof']} degrees of freedom, p = {f['p']:.3g}")
    if not f["rare_p"] > P_FLOOR:
        bad.append(f"too many very rare tokens: p = {f['rare_p']:.3g}")
    return f, bad


def _fit_note(f) -> str:
    return f"chi-square {f['chi2']:.1f} on {f['dof']} degrees of freedom, p = {f['p']:.3g}"


def draw_native(run: Run, srv, faces: Faces, params: dict, seed0: int, prompt="x", n: int | None = None):
    """Draw tokens from /completion. Returns (counts, others, sequences of face indexes, the first request)."""
    n = n or run.draws
    counts, other, seqs, first = [0] * len(faces.text), 0, [], None
    for i in range(math.ceil(n / PER_REQUEST)):
        body = srv.completion_body(prompt, n_predict=PER_REQUEST, seed=seed0 + i, return_tokens=True, **params)
        first = first or body
        r = srv.post("/completion", body)
        if r.get("tokens"):
            seq = [faces.index.get(t) for t in r["tokens"]]
            strays = seq.count(None)
        else:                       # builds without return_tokens: count the faces in the text, and the rest from the total
            seq = [faces.index[ch] for ch in r["content"] if ch in faces.index]
            strays = r["tokens_predicted"] - len(seq)
        for k in seq:
            if k is not None:
                counts[k] += 1
        other += strays
        seqs.append(seq)
    return counts, other, seqs, first


def _said(choice: dict) -> str:
    """All text of a reply. Some engines file a reply without a reasoning block under reasoning."""
    v = message_view(choice)
    return v["reasoning_content"] + v["content"]


def draw_chat(run: Run, srv, faces: Faces, params: dict, seed0: int, n: int | None = None):
    n = n or run.draws
    bodies = [{"messages": GO, "max_tokens": PER_REQUEST, "seed": seed0 + i, **params} for i in range(math.ceil(n / PER_REQUEST))]
    # llama.cpp gains nothing from requests at the same time here; engines that batch gain a lot
    with cf.ThreadPoolExecutor(1 if run.profile.native else len(bodies)) as ex:
        replies = list(ex.map(srv.chat, bodies))
    counts, other = [0] * len(faces.text), 0
    for r in replies:
        v = message_view(r["choices"][0])
        got = [faces.index[ch] for ch in v["reasoning_content"] + v["content"] if ch in faces.index]
        for k in got:
            counts[k] += 1
        other += r["usage"]["completion_tokens"] - len(got)
    return counts, other, bodies[0]


def _asked(run: Run) -> int:
    return PER_REQUEST * math.ceil(run.draws / PER_REQUEST)


CUTS = ("top_k", "top_p", "min_p")


def ordered(run: Run, params: dict) -> list[tuple]:
    """The sampler stages of a request in the order the engine documents."""
    cuts = [(k, params[k]) for k in CUTS if k in params]
    temp = [("temperature", params["temperature"])] if "temperature" in params else []
    return temp + cuts if run.profile.temperature_first else cuts + temp


def dice_checks(run: Run):
    """Laws read from the numbers the engine states. Nothing here depends on chance."""
    F = Faces(run)
    text, base, fam = F.text, F.base, run.fam

    with run.server("dice", slots=4, ctx=4096) as srv:

        def reported_native():
            body = srv.completion_body("x", n_predict=16, n_probs=12, seed=1, return_tokens=True)
            r = srv.post("/completion", body)
            items = r["completion_probabilities"]
            bad = [] if len(items) == 16 else [f"{len(items)} records for 16 tokens"]
            if "top_logprobs" in items[0]:
                bad += record_faults(items, r.get("tokens"), lambda pos: base, 12, F.ids, fam)
            else:                                   # the shape of builds before December 2024 holds probabilities only
                bad += [f"{t!r}: {p}" for t, _, p in _top(items[0]) if t in text and not _close_log(p, base.faces[text.index(t)])]
            run.judge("dice.reported.completion", "16 probability records equal the design (/completion)", bad,
                      expected=dict(zip(text, base.faces)), observed=items[:2], request=body)

        def reported_chat():
            k = run.profile.top_logprobs
            body = {"messages": GO, "max_tokens": 16, "logprobs": True, "top_logprobs": k, "seed": 1, "temperature": 1.0}
            r = srv.chat(body)
            v = message_view(r["choices"][0])
            items = v["records"]
            bad = [] if len(items) == 16 else [f"{len(items)} records for 16 tokens"]
            bad += record_faults(items, None, lambda pos: base, k, F.ids, fam, order=run.profile.alternatives)
            if "".join(i.get("token") or "" for i in items) != v["reasoning_content"] + v["content"]:
                bad.append("the records' tokens, joined, are not the reply")
            run.judge("dice.reported.chat", "16 probability records equal the design (chat completions)", bad,
                      expected=dict(zip(text, base.faces)), observed=items[:2], request=body)

            events = srv.chat_stream(body)
            s = assemble_stream(events)
            c = s["choices"].get(0) or {"records": []}
            bad = list(s["faults"]) + record_faults(c["records"], None, lambda pos: base, k, F.ids, fam, order=run.profile.alternatives)
            if len(c["records"]) != 16:
                bad.append(f"{len(c['records'])} records for 16 tokens")
            run.judge("dice.reported.stream", "16 probability records equal the design (streamed chat)", bad,
                      expected=dict(zip(text, base.faces)), observed=c["records"][:2], request=dict(body, stream=True))

        def reported_short():
            """Fewer alternatives than faces, so that a token that belongs on the list can be missing from it. The expected list is OpenAI's
            definition of top_logprobs: "the maximum number of most likely tokens to return at each token position", where "the number of
            returned tokens may be fewer than requested" (openai-python, types/chat/completion_create_params.py)."""
            k = 2
            body = {"messages": GO, "max_tokens": 16, "logprobs": True, "top_logprobs": k, "seed": 1, "temperature": 1.0}
            items = message_view(srv.chat(body)["choices"][0])["records"]
            bad = short_list_faults(items, k, F)
            if len(items) != 16:
                bad.append(f"{len(items)} records for 16 tokens")
            likely = [F.text[i] for i in sorted(range(len(text)), key=lambda i: -base.faces[i])[:k]]
            outside = sum(i.get("token") not in likely for i in items)
            run.judge("dice.reported.short-list", f"with top_logprobs {k} the alternatives are the {k} most likely tokens", bad, expected=likely, observed=items[:2],
                      note=f"{outside} of {len(items)} drawn tokens are not among them", request=body,
                      idle="" if outside else "every drawn token was among the most likely, so a list that gives them up for it could not show")

        def stated(cid, title, params, law, prompt="x"):
            def check():
                body = srv.completion_body(prompt, n_predict=1, n_probs=12, post_sampling_probs=True, seed=1, **params)
                item = srv.post("/completion", body)["completion_probabilities"][0]
                got = {t: p for t, _, p in _top(item)}
                want = dict(zip(text, law.faces))
                bad = [f"{ch!r}: {got.get(ch, 0.0):.9g}, the law says {p:.9g}" for ch, p in want.items() if not abs(got.get(ch, 0.0) - p) <= PROB_TOL]
                for t, p in got.items():            # floor tokens that made it into the list
                    if t not in want and p > 0 and not (law.floor_each > 0 and abs(p / law.floor_each - 1) < 1e-3):
                        bad.append(f"{t!r}: {p:.3g}, the law says {law.floor_each:.3g}")
                own = want.get(item.get("token"), law.floor_each)
                if not abs(_own(item) - own) <= PROB_TOL:
                    bad.append(f"the chosen token's own probability is {_own(item):.9g}, the law says {own:.9g}")
                worst = max(abs(got.get(ch, 0.0) - p) for ch, p in want.items())
                run.judge(f"dice.stated.{cid}", title, bad, note=f"largest difference {worst:.1e}", expected=want, observed=got, request=body)
            run.attempt(f"dice.stated.{cid}", title, check)

        def law(params, bias=None):
            return L.chain(L.logit_bias(base, bias) if bias else base, ordered(run, params))

        def greedy():
            body = srv.completion_body("x", n_predict=64, temperature=0.0, seed=3)
            r = srv.post("/completion", body)
            want = text[F.best] * 64
            run.judge("dice.greedy", "temperature 0 always picks the most likely token", [] if r["content"] == want else ["another token was picked"],
                      expected=want[:16] + "...", observed=r["content"], request=body)

        def counts():
            prompt = fam.encode("count these tokens, please")
            body = srv.completion_body(prompt, n_predict=5, seed=1)
            r = srv.post("/completion", body)
            want = {"tokens_evaluated": len(prompt), "tokens_predicted": 5, "stop_type": "limit"}
            got = {k: r.get(k) for k in want}
            if "stop_type" not in r and "stopped_limit" in r:     # builds before December 2024
                got["stop_type"] = "limit" if r["stopped_limit"] else "other"
            run.judge("dice.counts", "/completion counts its tokens and says why it stopped", [] if got == want else ["the counts are wrong"],
                      expected=want, observed=got, request=body)

        if fam.strict_replies and not run.profile.raw_replies:
            run.record("dice.reported.chat", "reported probabilities (chat)", INFO, note="not applicable: digits alone are not a valid reply in this family's format")
        else:
            run.attempt("dice.reported.chat", "reported probabilities (chat)", reported_chat)
            run.attempt("dice.reported.short-list", "a short list of alternatives", reported_short)
        if not run.profile.native:
            return
        run.attempt("dice.reported.completion", "reported probabilities", reported_native)
        run.attempt("dice.counts", "token counts", counts)
        run.attempt("dice.greedy", "greedy", greedy)
        stated("plain", "no sampler active", {}, base)
        stated("greedy", "temperature 0 leaves one token", {"temperature": 0.0}, law({"temperature": 0.0}))
        for t in (0.3, 0.7, 1.5, 2.0):
            stated(f"temperature-{t}", f"temperature {t}", {"temperature": t}, law({"temperature": t}))
        for k in (1, 2, 3, 6, 9):
            stated(f"top_k-{k}", f"top-k {k}", {"top_k": k}, law({"top_k": k}))
        # thresholds just below and just above a boundary, so that a threshold that is slightly off lands on the wrong side
        for p in (0.29, 0.31, 0.745, 0.755, 0.885, 0.895, 0.935, 0.945):
            stated(f"top_p-{p}", f"top-p {p}", {"top_p": p}, law({"top_p": p}))
        for p in (0.065, 0.068, 0.195, 0.205, 0.26, 0.27, 0.66, 0.67):
            stated(f"min_p-{p}", f"min-p {p}", {"min_p": p}, law({"min_p": p}))
        chain = {"top_k": 6, "top_p": 0.8, "temperature": 1.5}
        stated("chain", "top-k 6, top-p 0.8, temperature 1.5 together", chain, law(chain))
        for b in (-100.0, -1.0, 1.0):
            stated(f"logit_bias{b:+g}", f"logit bias {b:+g} on the most likely token", {"logit_bias": [[F.ids[0], b]]}, law({}, bias={0: b}))
        # penalties: the prompt is two 0s, a 1 and a 2; every face's logit is negative
        seen, prompt = {0: 2, 1: 1, 2: 1}, [F.ids[i] for i in (0, 0, 1, 2)]     # as token ids: some tokenizers join digits
        stated("penalties-off", "a prompt that holds faces changes nothing while the penalties are off", {}, base, prompt)
        for cid, title, params, kw in (
                ("repeat_penalty-1.3", "repeat penalty 1.3", {"repeat_penalty": 1.3}, {"repeat": 1.3}),
                ("presence_penalty-0.5", "presence penalty 0.5", {"presence_penalty": 0.5}, {"presence": 0.5}),
                ("frequency_penalty-0.3", "frequency penalty 0.3", {"frequency_penalty": 0.3}, {"frequency": 0.3}),
                ("penalties-all", "the three penalties together", {"repeat_penalty": 1.2, "presence_penalty": 0.4, "frequency_penalty": 0.2},
                 {"repeat": 1.2, "presence": 0.4, "frequency": 0.2})):
            stated(cid, title + " after the prompt 0012", dict(params, repeat_last_n=64), L.penalties(base, seen, **kw), prompt)


def draw_checks(run: Run):
    """Laws read from the tokens the engine really draws."""
    F = Faces(run)
    text, base = F.text, F.base
    asked = _asked(run)
    pool = Pool(run)
    chat = not run.fam.strict_replies or run.profile.raw_replies
    if not chat:
        run.record("draw.chat", "drawn tokens (chat)", INFO, note="not applicable: digits alone are not a valid reply in this family's format")
        if not run.profile.native:
            return

    def drawn(k, cid, title, params, law, extra=None):
        def check(srv):
            counts, other, seqs, body = draw_native(run, srv, F, dict(params, **(extra or {})), 1000 * k + 1)
            f, bad = _law_verdict(counts, other, law, asked)
            note = _fit_note(f)
            if cid == "plain":
                t = stats.pair_test(seqs, base.faces)
                note += f"; neighbouring draws independent: p = {t['p']:.3g}"
                if not t["p"] > P_FLOOR:
                    bad.append(f"neighbouring draws are not independent: p = {t['p']:.3g}")
            run.judge(f"draw.{cid}", f"{title}: {f['n']} drawn tokens fit the law", bad, note=note, expected=dict(zip(text, law.faces)),
                      observed=dict(zip(text, counts)) | {"other": other}, request=dict(body, seeds=f"{1000 * k + 1} and up, one per {PER_REQUEST} tokens"))
        pool.add(f"draw.{cid}", title, check)

    def drawn_chat(k, cid, title, params, law):
        def check(srv):
            full = {"temperature": 1.0, "top_p": 1.0, **dict(run.profile.chat_neutral), **params}
            counts, other, body = draw_chat(run, srv, F, full, 1000 * k + 1)
            f, bad = _law_verdict(counts, other, law, asked)
            run.judge(f"draw.chat.{cid}", f"{title}, chat completions: {f['n']} drawn tokens fit the law", bad, note=_fit_note(f),
                      expected=dict(zip(text, law.faces)), observed=dict(zip(text, counts)) | {"other": other}, request=body)
        pool.add(f"draw.chat.{cid}", title, check)

    def law(params):
        return L.chain(base, ordered(run, params))

    def order(srv, use_chat: bool):
        params = {"temperature": 2.0, "top_p": 0.9}
        laws = {"top-p first, then temperature": L.chain(base, [("top_p", 0.9), ("temperature", 2.0)]),
                "temperature first, then top-p": L.chain(base, [("temperature", 2.0), ("top_p", 0.9)])}
        if use_chat:
            counts, other, body = draw_chat(run, srv, F, {**dict(run.profile.chat_neutral), **params}, 9001)
        else:
            counts, other, _, body = draw_native(run, srv, F, params, 9001)
        fits = {name: not _law_verdict(counts, other, d, asked)[1] for name, d in laws.items()}
        seen = [name for name, ok in fits.items() if ok]
        want = list(laws)[1 if run.profile.temperature_first else 0]
        ps = ", ".join(f"{name}: p = {_law_verdict(counts, other, d, asked)[0]['p']:.3g}" for name, d in laws.items())
        title = "order of top-p and temperature is the documented one"
        if run.profile.name == "other":
            run.record("draw.order", "order of top-p and temperature", INFO, observed=seen, note=ps, request=body)
        else:
            run.judge("draw.order", title, [] if seen == [want] else [f"fits {seen or 'neither order'} ({ps})"], note=ps, expected=want, observed=seen, request=body)

    def seeds(srv):
        def sample(seed):
            body = {"messages": GO, "max_tokens": 200, "seed": seed, "temperature": 1.0, "top_p": 1.0}
            return _said(srv.chat(body)["choices"][0]), body
        (a, body), (b, _), (c, _) = sample(7), sample(7), sample(8)
        bad = (["the same seed gave another sample"] if a != b else []) + (["another seed gave the same sample"] if a == c else [])
        run.judge("draw.chat.seed", "chat: the same seed repeats a sample and another seed changes it", bad, expected="same, different",
                  observed=[a[:40], b[:40], c[:40]], request=body)

    def seeds_native(srv):
        bodies = [srv.completion_body("x", n_predict=200, seed=s) for s in (7, 7, 8)]
        a, b, c = (srv.post("/completion", x)["content"] for x in bodies)
        bad = (["the same seed gave another sample"] if a != b else []) + (["another seed gave the same sample"] if a == c else [])
        run.judge("draw.seed", "the same seed repeats a sample and another seed changes it", bad, expected="same, different",
                  observed=[a[:40], b[:40], c[:40]], request=bodies[0])

    def stream_same(srv):
        body = srv.completion_body("x", n_predict=300, seed=11, return_tokens=True)
        plain = srv.post("/completion", body)
        events = srv.post_stream("/completion", body)
        streamed = "".join(e.get("content", "") for e in events)
        bad = [f"error event: {e['error']}" for e in events if "error" in e]
        if len(plain["content"]) != 300 or streamed != plain["content"]:
            bad.append("the two samples differ")
        run.judge("draw.stream", "a streamed sample equals the non-streamed sample with the same seed", bad, expected=plain["content"][:40] + "...",
                  observed=streamed[:40] + "...", request=body)

    def n_choices(srv):
        body = {"messages": GO, "n": 2, "max_tokens": 64, "seed": 5, "temperature": 1.0, "top_p": 1.0}
        r = srv.chat(body)
        texts = [_said(c) for c in r["choices"]]
        idx = [c.get("index") for c in r["choices"]]
        bad = []
        if idx != [0, 1]:
            bad.append(f"choice indexes {idx}")
        if len(set(texts)) != len(texts):
            bad.append("the choices are identical")
        if not all(set(t) <= set(text) and len(t) == 64 for t in texts):
            bad.append("a choice is not 64 digits")
        if r["usage"]["completion_tokens"] != 128:
            bad.append(f"usage counts {r['usage']['completion_tokens']} generated tokens, not 128")
        run.judge("draw.n-choices", "n = 2 returns two different samples, numbered 0 and 1, and counts both", bad,
                  expected="2 choices of 64 digits", observed={"indexes": idx, "texts": texts, "usage": r["usage"]}, request=body)

    if chat:
        pool.add("draw.chat.seed", "seeds (chat)", seeds)
        pool.add("draw.n-choices", "n = 2", n_choices)
        drawn_chat(11, "plain", "temperature 1", {}, base)
        drawn_chat(12, "temperature-0.7", "temperature 0.7", {"temperature": 0.7}, law({"temperature": 0.7}))
    if not run.profile.native:
        drawn_chat(13, "top_p-0.9", "top-p 0.9", {"top_p": 0.9}, law({"top_p": 0.9}))
        if "top_k" in dict(run.profile.chat_neutral):
            drawn_chat(14, "top_k-3", "top-k 3", {"top_k": 3}, law({"top_k": 3}))
            drawn_chat(15, "min_p-0.25", "min-p 0.25", {"min_p": 0.25}, law({"min_p": 0.25}))
        pool.add("draw.order", "order of top-p and temperature", lambda srv: order(srv, True))
        pool.go("dice", "-draws", 1, slots=4, ctx=4096)
        return
    pool.add("draw.seed", "seeds", seeds_native)
    pool.add("draw.stream", "stream equals non-stream", stream_same)
    drawn(0, "plain", "no sampler active", {}, base)
    drawn(1, "temperature-0.7", "temperature 0.7", {"temperature": 0.7}, law({"temperature": 0.7}))
    drawn(2, "temperature-2", "temperature 2", {"temperature": 2.0}, law({"temperature": 2.0}))
    drawn(3, "top_k-3", "top-k 3", {"top_k": 3}, law({"top_k": 3}))
    drawn(4, "top_p-0.9", "top-p 0.9", {"top_p": 0.9}, law({"top_p": 0.9}))
    drawn(5, "min_p-0.25", "min-p 0.25", {"min_p": 0.25}, law({"min_p": 0.25}))
    chain = {"top_k": 6, "top_p": 0.8, "temperature": 1.5}
    drawn(6, "chain", "top-k 6, top-p 0.8, temperature 1.5 together", chain, law(chain))
    allowed = [p if 1 <= i <= 4 else 0.0 for i, p in enumerate(base.faces)]
    drawn(7, "grammar", "a grammar that allows only the digits 1 to 4", {}, L.Dist(allowed).norm(), extra={"grammar": "root ::= [1-4]+"})
    pool.add("draw.order", "order of top-p and temperature", lambda srv: order(srv, False))
    pool.go("dice", "-draws", run.width, slots=4, ctx=4096)


# ---- walk: a law that depends on the last token -------------------------------------------------------------------

class Walk:
    def __init__(self, run: Run):
        self.meta = run.manifest["instruments"]["walk"]["meta"]
        self.k, self.others = len(self.meta["logits"]), run.fam.vocab - len(self.meta["logits"])
        self.floor = self.meta["floor"]

    def law(self, last: int | None) -> L.Dist:
        return L.from_logits(I.walk_logits(self.meta, last), self.floor, self.others)

    def greedy(self, last: int | None, n: int) -> list[int]:
        out = []
        for _ in range(n):
            x = I.walk_logits(self.meta, last)
            last = max(range(self.k), key=lambda i: x[i])
            out.append(last)
        return out


def _transitions(walk: Walk, seqs: list[list], start: int | None) -> tuple[list[str], str]:
    """Do the drawn sequences follow the walk? One goodness-of-fit test per previous face."""
    counts = [[0] * walk.k for _ in range(walk.k)]
    bad, strays = [], 0
    for seq in seqs:
        for a, b in zip([start] + seq, seq):
            if b is None:
                strays += 1
            elif a is not None:
                counts[a][b] += 1
    if strays:
        bad.append(f"{strays} impossible tokens drawn")
    ps = []
    for a in range(walk.k):
        f = stats.goodness_of_fit(counts[a], [p for p in walk.law(a).faces])
        ps.append(f["p"])
        if not f["enough"]:
            bad.append(f"too few draws after face {a}")
        if not f["p"] > P_FLOOR / walk.k:
            bad.append(f"after face {a} the frequencies do not fit: p = {f['p']:.3g}")
    return bad, f"smallest of {walk.k} p-values {min(ps):.3g}"


def walk_checks(run: Run):
    if not run.profile.native:
        from . import completions
        return completions.walk_checks(run)
    F, walk = Faces(run), Walk(run)
    with run.server("walk", slots=4, ctx=4096) as srv:

        def reported():
            """Greedy from face 1 visits 3, 9, 7, 1, ...: every step has another law, and each record must show it."""
            path = walk.greedy(1, 12)
            before = [1] + path[:-1]
            body = srv.completion_body("1", n_predict=12, n_probs=12, temperature=0.0, return_tokens=True)
            r = srv.post("/completion", body)
            bad = [] if r["tokens"] == [F.ids[i] for i in path] else [f"the greedy path is {r['content']!r}"]
            if not bad:
                bad = record_faults(r["completion_probabilities"], r["tokens"], lambda pos: walk.law(before[pos]), 12, F.ids, run.fam)
            run.judge("walk.reported", "12 greedy steps: the right token and the right law at each", bad, expected="".join(F.text[i] for i in path),
                      observed=r["content"], request=body)

        def drawn():
            counts, other, seqs, body = draw_native(run, srv, F, {}, 20001, prompt="1")
            bad, note = _transitions(walk, seqs, 1)
            run.judge("walk.drawn", f"{sum(counts) + other} drawn tokens follow the law of the token before each", bad, note=note, request=body,
                      observed=dict(zip(F.text, counts)) | {"other": other})

        def batch():
            """Four sampled replies at once must each follow their own last token, and equal the reply each gets alone."""
            bodies = [srv.completion_body(F.text[i % 10], n_predict=200, seed=30 + i) for i in range(8)]
            alone = [srv.post("/completion", b)["content"] for b in bodies]
            with cf.ThreadPoolExecutor(4) as ex:
                together = list(ex.map(lambda b: srv.post("/completion", b)["content"], bodies))
            wrong = [i for i, (a, b) in enumerate(zip(alone, together)) if a != b]
            run.judge("walk.parallel", "8 seeded replies are the same alone and four at a time", [f"replies {wrong} differ"] if wrong else [],
                      expected=[a[:30] for a in alone], observed=[b[:30] for b in together], request=bodies[0])

        run.attempt("walk.reported", "greedy steps and laws", reported)
        run.attempt("walk.drawn", "drawn transitions", drawn)
        run.attempt("walk.parallel", "parallel replies", batch)


# ---- mirror -------------------------------------------------------------------------------------------------------

CITY = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather: temperature < 50 & \"wind\", 'gusts' > 3, in Zürich or 東京.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "maximum": 14}}, "required": ["city"]}}}
BIG = {"type": "function", "function": {
    "name": "f", "description": "d", "parameters": {"type": "object", "properties": {
        "n": {"type": "integer", "minimum": -9223372036854775808, "maximum": 18446744073709551615}}}}}


def _called(name: str, arguments: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "functions." + name + ":0", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}]}


CHAT_SHAPES = [
    ("system-user", [{"role": "system", "content": "You are a test."}, {"role": "user", "content": "Read me back, please: 12345"}], None),
    ("user-unicode", [{"role": "user", "content": "Zażółć gęślą jaźń, 日本語, 🧪 and a tab\there"}], None),
    ("three-turns", [{"role": "user", "content": "First question?"}, {"role": "assistant", "content": "First answer."},
                     {"role": "user", "content": "Second question?"}], None),
    ("white-space", [{"role": "system", "content": "  two spaces before, two after  "}, {"role": "user", "content": " x\r\ny \n"},
                     {"role": "assistant", "content": "z"}, {"role": "user", "content": "\tlast  "}], None),
    ("decomposed", [{"role": "user", "content": "cafe\u0301 a\u030a"}], None),
    ("with-tool", [{"role": "user", "content": "Weather in Paris?"}], [CITY]),
    ("tool-history", [{"role": "user", "content": "Weather in Paris?"}, _called("get_weather", {"city": "Paris", "days": 2}),
                      {"role": "tool", "tool_call_id": "functions.get_weather:0", "content": "{\"sky\": \"grey\"}"}], None),
    ("reasoning-history", [{"role": "user", "content": "Go on."}, dict(_called("get_weather", {"city": "Oslo"}), reasoning_content="I need the weather."),
                           {"role": "tool", "tool_call_id": "functions.get_weather:0", "content": "rain"}], None),
    ("large-integers", [{"role": "user", "content": "x"}], [BIG]),
]


def _for_template(messages: list[dict]) -> list[dict]:
    """The same messages as a chat template expects them: tool-call arguments as an object, not as JSON text, and the
    earlier reasoning also under the name `thinking`, which is where gpt-oss's template reads it."""
    out = copy.deepcopy(messages)
    for m in out:
        if "reasoning_content" in m:
            m["thinking"] = m["reasoning_content"]
        for tc in m.get("tool_calls") or []:
            tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
    return out


def usage_faults(usage: dict | None, prompt: int, completion: int | None) -> list[str]:
    if not usage:
        return ["the reply has no usage"]
    bad = []
    if usage.get("prompt_tokens") != prompt:
        bad.append(f"prompt_tokens is {usage.get('prompt_tokens')}, the model received {prompt}")
    if completion is not None and usage.get("completion_tokens") != completion:
        bad.append(f"completion_tokens is {usage.get('completion_tokens')}, the model wrote {completion}")
    if usage.get("total_tokens") != (usage.get("prompt_tokens") or 0) + (usage.get("completion_tokens") or 0):
        bad.append(f"total_tokens is {usage.get('total_tokens')}, not the sum")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is not None and not 0 <= cached <= prompt:
        bad.append(f"cached_tokens is {cached} for a prompt of {prompt}")
    return bad


def mirror_checks(run: Run):
    """What the model received. The actor computes the same function as the mirror thirty times faster, so it does the
    reading back here; the 255-layer mirror itself is run on raw prompts, where its depth is the point."""
    meta = run.manifest["instruments"]["actor"]["meta"]
    period = int(meta["period"])
    cycle = {int(k): int(v) for k, v in meta["cycle"].items()}
    rng = random.Random(20261222)
    ordinary = [t for t in range(1000, min(100000, run.fam.vocab)) if t not in cycle and t not in run.fam.added]
    slots, fam = 4, run.fam

    def prompt(n):
        return [rng.choice(ordinary) for _ in range(n)]

    def expect(ctx, n=period):
        return I.mirror_expect(ctx, n, period, cycle)

    def deep():
        with run.server("mirror", slots=1, ctx=4096) as srv:
            raw(srv, "mirror.raw", "the 255-layer mirror reads back prompts given as token lists", [1, 40, period, period + 44])

    def raw(srv, cid, title, lengths):
        bad, body = [], None
        for n in lengths:
            ctx = prompt(n)
            body = srv.completion_body(ctx, n_predict=period, temperature=0.0, return_tokens=True)
            r = srv.post("/completion", body)
            if r["tokens"] != expect(ctx):
                bad.append(f"wrong tokens after a prompt of {n}")
            if (r.get("tokens_evaluated"), r.get("tokens_predicted")) != (n, period):
                bad.append(f"counts {r.get('tokens_evaluated')} and {r.get('tokens_predicted')} for {n} and {period} tokens")
        run.judge(cid, f"{title} (lengths {lengths})", bad, expected="every generated token equals the formula", observed=bad or "all exact", request=body)

    if run.profile.native:
        run.attempt("mirror.raw", "raw prompts", deep)
    with run.server("actor", slots=slots, ctx=4096, tag="-mirror") as srv:

        def raw_text():
            s = "Plain text, no template: déjà vu, 東京 🧪\n\n  indented\tand spaced  "
            ctx = fam.encode(s)
            if fam.config.get("add_bos_token") or (fam.bos is not None and fam.tok.encode("x").ids[0] == fam.bos):
                ctx = [fam.bos] + ctx
            body = srv.completion_body(s, n_predict=period, temperature=0.0, return_tokens=True)
            r = srv.post("/completion", body)
            bad = [] if r["tokens"] == expect(ctx) else ["the model received other tokens"]
            if r.get("tokens_evaluated") != len(ctx):
                bad.append(f"tokens_evaluated is {r.get('tokens_evaluated')}, not {len(ctx)}")
            run.judge("mirror.text", "a text prompt reaches the model as the reference tokenizer splits it", bad, expected=ctx,
                      observed=r["tokens"], request=body)

        def chat_shape(name, messages, tools):
            title = "the chat prompt the model received equals the reference rendering"
            try:
                want_text = render(fam, _for_template(messages), tools=tools)
            except Exception as e:  # noqa: BLE001  the family's template refuses this conversation
                run.record(f"mirror.chat.{name}", title, INFO, note=f"not applicable: the family's template raises {type(e).__name__}: {e}"[:200])
                return
            want_ctx = fam.encode(want_text)
            if len(want_ctx) > period and not run.profile.native:
                run.record(f"mirror.chat.{name}", title, INFO, note=f"not run: the prompt has {len(want_ctx)} tokens and this mirror reads back {period}")
                return
            body = {"messages": messages, **({"tools": tools} if tools else {})}
            want = expect(want_ctx, period + max(0, len(want_ctx) - period))
            if run.profile.native:
                # by token id, before any reply parsing: the server's own rendering, sent to the plain endpoint
                try:
                    text = srv.post("/apply-template", body)["prompt"]
                except HttpError as e:
                    if e.status not in (404, 501):
                        raise
                    run.record(f"mirror.prompt.{name}", title, INFO, note="this build has no /apply-template")
                else:
                    got = srv.completion(text, n_predict=period, temperature=0.0, return_tokens=True)["tokens"]
                    # llama.cpp takes the start token off the text and puts it back when it tokenizes; the ids show both
                    bos = fam.decode([fam.bos]) if fam.bos is not None else ""
                    bad = [] if text in (want_text, want_text.removeprefix(bos)) else [f"the rendered text differs: {_first_difference(want_text, text)}"]
                    if got != want[:period]:
                        bad.append("the token ids differ")
                    run.judge(f"mirror.prompt.{name}", "the rendered prompt equals the reference, as text and as token ids", bad, expected=want_text,
                              observed=text, request=body)
            if run.fam.strict_replies and not run.profile.raw_replies:
                run.record(f"mirror.chat.{name}", title, INFO, note="not applicable: in this family's reply format a prompt read back is not a valid reply")
                return
            if not run.profile.native and run.profile.reasoning_twice:      # some engines read the earlier reasoning under this name
                body["messages"] = [{**m, "reasoning": m["reasoning_content"]} if "reasoning_content" in m else m for m in messages]
            body = {**body, "max_tokens": period, "temperature": 0.0, "logprobs": True, "top_logprobs": 1}
            try:
                r = srv.chat(body)
            except HttpError as e:                         # an engine may refuse probabilities together with tools
                if run.profile.native or e.status not in (400, 500) or "logprob" not in e.body:
                    raise
                body = {k: v for k, v in body.items() if "logprobs" not in k}
                r = srv.chat(body)
            view = message_view(r["choices"][0])
            text, want_reply = view["reasoning_content"] + view["content"], fam.decode(want[:period])
            if len(want_ctx) > period:         # the reply starts in the middle of the prompt; some parsers trim its first white space
                text, want_reply = text.lstrip(), want_reply.lstrip()
            run.judge(f"mirror.chat.{name}", title, [] if text == want_reply else [f"the reply differs: {_first_difference(want_reply, text)}"],
                      expected={"tokens": len(want_ctx), "text": want_text}, observed=text, request=body)
            run.judge(f"mirror.usage.{name}", "usage counts the tokens the model received and wrote", usage_faults(r.get("usage"), len(want_ctx), period),
                      expected={"prompt_tokens": len(want_ctx), "completion_tokens": period}, observed=r.get("usage"), request=body)
            if "logprobs" not in body:
                run.record(f"mirror.records.{name}", "probability records", INFO, note="the engine refuses probabilities for this request")
                return
            recs = view["records"]
            bad = [] if len(recs) == period else [f"{len(recs)} records for {period} generated tokens"]
            if view["token_ids"] and view["token_ids"] != want[:period] and not bad:
                bad.append("the records carry other token ids")
            if any(not abs(rec.get("logprob", 1.0)) < 1e-6 for rec in recs):      # the right token leads by 40 logits
                bad.append("a record's own log-probability is not 0")
            run.judge(f"mirror.records.{name}", "one probability record per generated token, each with that token's id", bad,
                      expected=f"{period} records", observed=f"{len(recs)} records for {period} generated tokens", request=body)

        def parallel():
            shared, jobs = prompt(40), []
            for i in range(24):
                n = rng.randint(3, 199)
                jobs.append((shared + prompt(n))[:n + 10] if i % 3 == 0 else prompt(n))

            def one(ctx):
                got = srv.post("/completion", {"prompt": ctx, "n_predict": period, "temperature": 0.0, "return_tokens": True})["tokens"]
                return got == expect(ctx)

            wrong = 0
            for _ in range(2):
                with cf.ThreadPoolExecutor(slots) as ex:
                    wrong += sum(1 for ok in ex.map(one, jobs) if not ok)
            run.judge("mirror.parallel", f"{2 * len(jobs)} requests over {slots} slots with the prompt cache on each read back their own prompt",
                      [f"{wrong} wrong"] if wrong else [], expected="0 wrong", observed=f"{wrong} wrong", request={"prompts": jobs, "n_predict": period, "temperature": 0.0})

        if run.profile.native:
            run.attempt("mirror.text", "text prompt", raw_text)
        for name, messages, tools in CHAT_SHAPES:
            run.attempt(f"mirror.chat.{name}", "chat prompt", lambda m=messages, t=tools, n=name: chat_shape(n, m, t))
        if run.profile.native:
            run.attempt("mirror.parallel", "parallel slots", parallel)


def _first_difference(want: str, got: str) -> str:
    i = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
    return f"at character {i}, expected {want[i:i + 40]!r}, got {got[i:i + 40]!r}"


# ---- state: what an engine keeps between tokens and between requests ----------------------------------------------

def slot_file_faults(saved: dict, restored: dict, n: int) -> list[str]:
    """What the two replies say about a slot that held a prompt of n tokens, or those and the first token of the reply."""
    a, b = saved.get("n_saved"), restored.get("n_restored")
    return [] if a in (n, n + 1) and a == b else [f"n_saved is {a} and n_restored {b} for a prompt of {n} tokens"]


def state_checks(run: Run):
    meta = run.manifest["instruments"]["mirror"]["meta"]
    period = int(meta["period"])
    cycle = {int(k): int(v) for k, v in meta["cycle"].items()}
    rng = random.Random(20261224)
    ordinary = [t for t in range(1000, min(100000, run.fam.vocab)) if t not in cycle and t not in run.fam.added]
    F, walk = Faces(run), Walk(run)

    def prompt(n):
        return [rng.choice(ordinary) for _ in range(n)]

    def context_shift():
        """Each layer of the mirror looks one position back, at a token that a context shift never removes, and what it
        finds there was worked out before the shift. So the reply goes on as if nothing had been dropped."""
        ctx = prompt(60)
        n = 900
        with run.server("mirror", slots=1, ctx=512, args=("--context-shift",), tag="-shift") as srv:
            body = srv.completion_body(ctx, n_predict=n, temperature=0.0, return_tokens=True)
            r = srv.post("/completion", body)
        want = I.mirror_expect(ctx, n, period, cycle)
        same = next((i for i, (a, b) in enumerate(zip(want, r["tokens"])) if a != b), min(len(want), len(r["tokens"])))
        run.judge("state.context-shift", f"{n} tokens in a context of 512: the reply survives the context shifts",
                  [] if r["tokens"] == want else [f"wrong from token {same} of {len(r['tokens'])}"], expected=f"{n} right tokens", observed=f"{same} right tokens", request=body)

    def slot_save():
        folder = os.path.join(run.work_dir, "slots")
        os.makedirs(folder, exist_ok=True)
        a, b, more = prompt(150), prompt(170), prompt(20)
        # without the prompt cache in memory, which would hand the same tokens back if the restore did nothing
        with run.server("actor", slots=1, ctx=4096, args=("--slot-save-path", folder + os.sep, "--cache-ram", "0"), tag="-slots") as srv:
            def ask(ctx, n=period):
                body = {**NEUTRAL, "prompt": ctx, "n_predict": n, "temperature": 0.0, "return_tokens": True, "cache_prompt": True, "id_slot": 0}
                return srv.post("/completion", body)
            ask(a, 1)
            saved = srv.post("/slots/0?action=save", {"filename": "a.bin"})
            ask(b, 1)
            restored = srv.post("/slots/0?action=restore", {"filename": "a.bin"})
            r = ask(a + more)
        reused = (r.get("timings") or {}).get("cache_n")
        bad = [] if r["tokens"] == I.mirror_expect(a + more, period, period, cycle) else ["wrong tokens after the restore"]
        if reused is not None and reused < len(a) - 1:
            bad.append(f"only {reused} of {len(a)} restored tokens were used")
        bad += slot_file_faults(saved, restored, len(a))
        run.judge("state.slot-restore", "a prompt saved to disk and restored after another one is continued correctly", bad,
                  expected=f"right tokens, {len(a)} of them from the restored state", observed={"saved": saved.get("n_saved"), "reused": reused},
                  request={"first": a, "second": b, "third": a + more})

    def draft():
        """The walk, with the dice as its draft model. A draft may change the speed and nothing else."""
        args = ("-md", run.gguf("dice"), "--spec-type", "draft-simple", "--spec-draft-n-max", "4")
        with run.server("walk", slots=1, ctx=4096, args=args, tag="-draft") as srv:
            path = walk.greedy(1, 200)
            body = srv.completion_body("1", n_predict=200, temperature=0.0, return_tokens=True)
            r = srv.post("/completion", body)
            tried = (r.get("timings") or {}).get("draft_n", 0)
            bad = [] if r["tokens"] == [F.ids[i] for i in path] else ["the greedy reply differs"]
            if not tried:
                bad.append("no token was drafted, so nothing was tested")
            run.judge("state.draft.greedy", "with a draft model, greedy decoding still follows the target model", bad, expected="".join(F.text[i] for i in path),
                      observed=r["content"], note=f"{tried} tokens drafted", request=body)
            counts, other, seqs, body = draw_native(run, srv, F, {}, 40001, prompt="1", n=min(run.draws, 2000))
            bad, note = _transitions(walk, seqs, 1)
            run.judge("state.draft.drawn", f"with a draft model, {sum(counts) + other} drawn tokens still follow the target's law", bad, note=note,
                      observed=dict(zip(F.text, counts)) | {"other": other}, request=body)

    todo = [("state.context-shift", "context shift", context_shift), ("state.slot-restore", "slot save and restore", slot_save),
            ("state.draft", "draft model", draft)]
    with cf.ThreadPoolExecutor(min(run.width, len(todo))) as ex:      # each has a server of its own
        list(ex.map(lambda t: run.attempt(*t), todo))
    run.results.sort(key=lambda r: next((i for i, t in enumerate(todo) if r["id"].startswith(t[0])), -1))


# ---- actor --------------------------------------------------------------------------------------------------------

def _pairs(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"repeated key in {keys}")
    return dict(pairs)


def _constant(name):
    raise ValueError(f"{name} is not JSON")


def typed(arguments: str) -> str:
    """JSON text in one fixed spelling, so that false differs from 0 and 420 from 420.0. Key order does not count."""
    try:
        return json.dumps(json.loads(arguments, object_pairs_hook=_pairs, parse_constant=_constant), sort_keys=True, ensure_ascii=False)
    except ValueError as e:
        return f"INVALID ({e}): {arguments}"


def _text_ok(got: str, want: str, exact: bool, strict_space: bool) -> bool:
    if exact or got == want:
        return got == want
    if not strict_space:
        return got.strip() == want.strip()
    # The line break next to a block belongs to the format. It may be left in once; anything more was not in the reply.
    return bool(want) and got in ("\n" + want, want + "\n", "\n" + want + "\n")


def _judge(view: dict, expect: dict, exact: bool, strict_space: bool = True) -> list[str]:
    bad = []
    if not _text_ok(view["content"], expect.get("content", ""), exact, strict_space):
        bad.append(f"content {view['content']!r}")
    if not _text_ok(view["reasoning_content"], expect.get("reasoning", ""), False, strict_space):
        bad.append(f"reasoning {view['reasoning_content']!r}")
    calls = [(c["name"], typed(c["arguments"])) for c in view["tool_calls"]]
    want = [(n, json.dumps(a, sort_keys=True, ensure_ascii=False)) for n, a in expect.get("tool_calls", [])]
    if calls != want:
        bad.append(f"tool calls {calls!r}")
    if view["finish_reason"] != expect["finish"]:
        bad.append(f"finish_reason {view['finish_reason']!r}")
    return bad + view.get("faults", [])


def _comparable(view: dict) -> dict:
    return {"content": view["content"], "reasoning_content": view["reasoning_content"], "finish_reason": view["finish_reason"],
            "tool_calls": [(c["name"], c["arguments"]) for c in view["tool_calls"]]}


def actor_checks(run: Run, cases=None):
    actor = Actor(run.fam, run.manifest)
    cases = cases if cases is not None else cases_for(run.fam)
    period, fam, native = actor.period, run.fam, run.profile.native
    rng = random.Random(20261223)
    ordinary = [t for t in range(1000, min(100000, fam.vocab)) if t not in actor.cycle and t not in fam.added and t not in (actor.fill, actor.sep)]
    strict = run.profile.strict_space

    with run.server("actor", slots=4, ctx=4096) as srv:

        def rendered(body) -> str:
            return srv.post("/apply-template", {k: v for k, v in body.items() if k in ("messages", "tools")})["prompt"]

        def read_end(body) -> str:
            """The actor's reply to a calibration message. Before any reply parser, where the engine offers that."""
            if native:
                try:
                    return srv.completion(rendered(body), n_predict=period, temperature=0.0)["content"]
                except HttpError as e:
                    if e.status not in (404, 501):
                        raise
            elif fam.strict_replies and not run.profile.raw_replies:
                # a calibration reply is no valid reply here, so the end of the prompt is taken from the reference rendering;
                # if the engine renders another one, the scripted reply comes out cut or late and the check fails
                ctx = fam.encode(render(fam, _for_template(body["messages"]), tools=body.get("tools")))
                return fam.decode(I.mirror_expect(ctx, period, period, actor.cycle))
            v = message_view(srv.chat({**body, "temperature": 0.0})["choices"][0])
            return v["reasoning_content"] + v["content"]

        def raw():
            bad, body, lengths = [], None, (1, 3, 100, period, period + 1, 700, 1500)
            for n in lengths:
                ctx = [rng.choice(ordinary) for _ in range(n)]
                body = srv.completion_body(ctx, n_predict=period + 20, temperature=0.0, return_tokens=True)
                if srv.post("/completion", body)["tokens"] != I.mirror_expect(ctx, period + 20, period, actor.cycle):
                    bad.append(f"wrong after a prompt of {n} tokens")
            run.judge("actor.raw", f"after any prompt the actor writes the token {period} places back (prompts of {list(lengths)} tokens)", bad,
                      expected="every generated token equals the formula", observed=bad or "all exact", request=body)

        def case_check(case):
            cid = "actor." + case["id"]
            body = {"messages": copy.deepcopy(case["messages"])}
            if case.get("tools"):
                body["tools"] = case["tools"]
            body.update(case.get("params", {}))
            if run.profile.tagless_is_reasoning and "<think>" not in case["reply"]:
                body["chat_template_kwargs"] = {"enable_thinking": False}
            req, want = actor.request(read_end, body, case["reply"])
            req.setdefault("temperature", 0.0)
            exact = bool(case.get("exact"))
            expect = {"content": "", **case["expect"]}
            shown = {"reply the model was made to give": case["reply"], **expect}
            made = case.get("made", len(want))                 # tokens the model writes before it is stopped

            def verdict(cid_, title, bad, **kw):
                if bad and case.get("advice"):                 # not settled by the format: report, do not judge
                    run.record(cid_, title, INFO, note=case["advice"] + ": " + complaints(bad), **kw)
                else:
                    run.judge(cid_, title, bad, **kw)

            prompt_tokens = None
            if native:
                title = "the model emitted exactly the scripted tokens for this prompt"
                try:
                    text = rendered(req)
                except HttpError as e:
                    if e.status not in (404, 501):
                        raise
                    run.record(cid + ".said", title, INFO, note="this build has no /apply-template")
                else:
                    b = srv.completion_body(text, n_predict=len(want) + 8, temperature=0.0, return_tokens=True)
                    r = srv.post("/completion", b)
                    got, prompt_tokens = r["tokens"], r.get("tokens_evaluated")
                    bad = [] if [t for t in got if t != fam.eos] == [t for t in want if t != fam.eos] else ["other tokens"]
                    if r.get("stop_type") not in (None, "eos"):
                        bad.append(f"stop_type is {r['stop_type']}, but the script ends with the end-of-turn token")
                    run.judge(cid + ".said", title, bad, expected=fam.decode(want), observed=fam.decode(got), request=b)

            r = srv.chat(req)
            plain = message_view(r["choices"][0])
            bad = _judge(plain, expect, exact, strict)
            if prompt_tokens is None:
                prompt_tokens = (r.get("usage") or {}).get("prompt_tokens")
            bad += usage_faults(r.get("usage"), prompt_tokens, made if native else None)
            verdict(cid + ".plain", "the parsed reply is what the scripted reply means", bad, expected=shown,
                    observed={**_comparable(plain), "usage": r.get("usage")}, request=req)

            sreq = {**req, "stream_options": {"include_usage": True}}
            s = assemble_stream(srv.chat_stream(sreq))
            streamed = s["choices"].get(0, {"content": "", "reasoning_content": "", "tool_calls": [], "finish_reason": None, "pieces": 0})
            bad = _judge(streamed, expect, exact, strict) + s["faults"]
            if s["usage"] is None:
                bad.append("no usage, although the request asked for it")
            else:
                bad += [f"streamed {x}" for x in usage_faults(s["usage"], prompt_tokens, made if native else None)]
            if len(s["choices"]) > 1:
                bad.append(f"{len(s['choices'])} choices, one was asked for")
            words = len(expect["content"].split()) + len(expect.get("reasoning", "").split())
            if words >= 4 and streamed["pieces"] < 2:
                bad.append("the text came in one piece, not as it was written")
            verdict(cid + ".stream", "the streamed reply, joined, is what the scripted reply means", bad, expected=shown,
                    observed={**_comparable(streamed), "usage": s["usage"], "pieces": streamed["pieces"]}, request=dict(sreq, stream=True))

            a, b = _comparable(plain), _comparable(streamed)
            for x in (a, b):
                if not strict:
                    x["content"], x["reasoning_content"] = x["content"].strip(), x["reasoning_content"].strip()
                x["tool_calls"] = [(n, typed(v)) for n, v in x["tool_calls"]]
            run.judge(cid + ".same", "streamed and non-streamed replies are the same", [] if a == b else [f"{k} differs" for k in a if a[k] != b[k]],
                      expected=a, observed=b, request=req)

        def n_two():
            case = next(c for c in cases if c.get("exact") and not c.get("params"))
            body = {"messages": copy.deepcopy(case["messages"])}
            if run.profile.tagless_is_reasoning:
                body["chat_template_kwargs"] = {"enable_thinking": False}
            req, _ = actor.request(read_end, body, case["reply"])
            # the right token leads by 40, so it is drawn at temperature 1 too, and some engines refuse n = 2 at 0
            req |= {"n": 2, "temperature": 1.0, "top_p": 1.0}
            r = srv.chat(req)
            views = [message_view(c) for c in r["choices"]]
            idx = [c.get("index") for c in r["choices"]]
            bad = [] if idx == [0, 1] else [f"choice indexes {idx}"]
            for v in views:
                bad += _judge(v, {"content": "", **case["expect"]}, True, strict)
            run.judge("actor.n-choices", "n = 2 returns the scripted reply twice, numbered 0 and 1", bad, expected="2 identical choices, indexes [0, 1]",
                      observed={"indexes": idx, "contents": [v["content"] for v in views]}, request=req)

        if native:
            run.attempt("actor.raw", "raw register", raw)
        for case in cases:
            run.attempt("actor." + case["id"], "scripted reply", lambda c=case: case_check(c))
        if any(c.get("exact") and not c.get("params") for c in cases):
            run.attempt("actor.n-choices", "n = 2", n_two)


from . import apichecks, moechecks, serverchecks  # noqa: E402  at the end, because they use this module
from . import findings  # noqa: E402

GROUPS = {"dice": dice_checks, "draw": draw_checks, "walk": walk_checks, "mirror": mirror_checks, "actor": actor_checks, "state": state_checks,
          "hybrid": hybrid_checks,
          "moe": lambda run: moechecks.moe_checks(run),
          "moedraw": lambda run: moechecks.moe_draw_checks(run),
          "window": window_checks,
          "adapter": lambda run: adapter_checks.adapter_checks(run),
          "schema": lambda run: serverchecks.schema_checks(run),
          "api": lambda run: apichecks.api_checks(run)}
GROUPS |= {"dice": lambda run: (dice_checks(run), serverchecks.dice_more(run)),
           "mirror": lambda run: (mirror_checks(run), serverchecks.mirror_more(run)),
           "actor": lambda run: (actor_checks(run), serverchecks.actor_more(run)),
           "state": lambda run: (state_checks(run), apichecks.state_more(run))}
GROUPS |= {g: lambda run, g=g, first=GROUPS[g]: (first(run), findings.more(g, run)) for g in ("dice", "mirror", "actor", "state", "schema", "api")}
NATIVE_ONLY = ("walk", "state", "hybrid", "moe", "moedraw", "adapter", "schema", "api")       # these need llama.cpp's own endpoints, or its command line
INSTRUMENTS_OF = {"dice": ("dice",), "draw": ("dice",), "walk": ("walk",), "mirror": ("mirror", "actor"), "actor": ("actor",),
                  "state": ("mirror", "actor", "walk", "dice"), "hybrid": ("hybrid",), "moe": ("moe",), "moedraw": ("moe",),
                  "window": ("window",), "adapter": ("dice", "walk", "actor"), "schema": ("dice", "actor"), "api": ("dice", "actor")}


def _hardware(gpu_layers: int) -> dict:
    cpu = ""
    with contextlib.suppress(OSError, StopIteration), open("/proc/cpuinfo") as f:
        cpu = next(ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name"))
    return {"system": platform.platform(), "cpu": cpu or platform.processor(), "threads": os.cpu_count(),
            "gpu_layers": gpu_layers}


def run_all(run: Run, groups=tuple(GROUPS), jobs: int = 1) -> dict:
    """Run the groups, `jobs` at a time. Every group starts servers of its own, so they do not share any state."""
    groups = [g for g in groups if run.profile.native or g not in NATIVE_ONLY or (g == "walk" and run.profile.completions)]

    took = {}

    def one(g):
        t0 = time.time()
        try:
            GROUPS[g](run)
        except EngineGone as e:
            if not any(r["verdict"] == ERROR and r["id"].split(".")[0] == g for r in run.results):      # gone before the first check
                run.record(g + ".start", "the engine answers", ERROR, note=str(e)[:500])
        except Exception as e:  # noqa: BLE001  e.g. the server would not start on this instrument
            run.record(g + ".start", "the server starts on this instrument", ERROR, note=f"{type(e).__name__}: {e}"[:300])
        took[g] = round(time.time() - t0, 1)

    with cf.ThreadPoolExecutor(max(1, jobs)) as ex:
        list(ex.map(one, groups))
    place = {g: i for i, g in enumerate(GROUPS)}
    run.results.sort(key=lambda r: place.get(r["id"].split(".")[0], 99))     # stable: the order within a group is kept
    used = {k for g in groups for k in INSTRUMENTS_OF[g]}
    engine = {"name": run.profile.name, "arguments": list(run.server_args), "weights": run.weights}
    if run.binary:
        engine |= {"binary": os.path.basename(run.binary), "version": binary_version(run.binary)}
        if run.offload:
            engine["offload"] = run.offload
    return {"engine": engine, "hardware": _hardware(run.gpu_layers),
            "instruments": {k: {"gguf_sha256": v["gguf_sha256"], "weights_sha256": v["weights_sha256"], "kind": v["kind"]}
                            for k, v in run.manifest["instruments"].items() if k in used},
            "family": run.manifest["family"], "testnzort": run.manifest["testnzort"], "groups": groups, "draws_per_law": run.draws,
            "seconds": round(time.time() - run.started, 1), "seconds_per_group": took, "summary": run.summary(), "results": run.results}
