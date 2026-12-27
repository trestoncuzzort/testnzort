"""A fault-injecting proxy: sits between the suite and llama-server and changes one thing in what passes through.

Each Fault describes one mistake an engine could make. It has up to four hooks:

  request(path, body)              change the request before the server sees it
  response(path, body, reply)      change a non-streamed reply
  events(path, body, events)       change the list of decoded server-sent events of a streamed reply
  arguments(args)                  change the command line of a server that is started for the check: the engine itself
                                   then computes something else, such as a window of another size

A hook edits its last argument in place, or returns a new one. `on` names the instruments a fault is planted on. The proxy counts the messages a fault really changed, so
a fault that never met anything to change is told apart from one the checks looked at and accepted.

tools/run_mutants.py runs the suite through this proxy once per fault.
"""
from __future__ import annotations

import copy
import json
import threading
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHAT, COMPLETION = "/v1/chat/completions", "/completion"


@dataclass
class Fault:
    name: str
    area: str                       # sampling, probabilities, text, bookkeeping, stream, prompt, experts, window, state, adapter, schema or endpoints
    what: str
    groups: tuple = ("actor",)      # the groups that should notice; the others are run as well when these do not
    request: Callable | None = None
    response: Callable | None = None
    events: Callable | None = None
    draws: int = 2000
    no_done: bool = False           # leave out the closing "data: [DONE]" of a stream
    arguments: Callable | None = None
    on: tuple = ()                  # only on these instruments; empty: on all

    def planted_on(self, kind: str) -> bool:
        return not self.on or kind in self.on


class Proxy:
    """Forwards to `target`, which serves the instrument `kind`; `fault` can be replaced between runs."""

    def __init__(self, target: str, kind: str = ""):
        self.target, self.kind, self.fault = target, kind, None
        self.seen = self.changed = 0
        self.broken = None              # a hook that raised: the fault was not planted, and says nothing
        self.lock = threading.Lock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, status, data, ctype="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                with urllib.request.urlopen(proxy.target + self.path, timeout=600) as r:
                    self.reply(r.status, r.read(), r.headers.get("Content-Type", "application/json"))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                f = proxy.fault
                if isinstance(body, dict) and body.get("stream") and not (f and (f.events or f.no_done)):
                    proxy.relay(self, body)
                else:
                    self.reply(*proxy.handle(self.path, body))

        class Server(ThreadingHTTPServer):
            request_queue_size = 128            # Python's 5 is too few for `moedraw`: connections were reset
            daemon_threads = True

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def set(self, fault: Fault | None):
        self.fault, self.seen, self.changed, self.broken = fault if fault and fault.planted_on(self.kind) else None, 0, 0, None

    def _apply(self, hook, value, *args):
        """(new value, did it change). Compared as JSON text, so a changed key order counts."""
        if hook is None:
            return value, False
        before = json.dumps(value)
        try:
            out = hook(*args, value)
        except Exception as e:  # noqa: BLE001
            self.broken = f"{type(e).__name__}: {e}"
            return json.loads(before), False
        value = value if out is None else out
        return value, json.dumps(value) != before

    def relay(self, handler, body: dict):
        """A stream that no fault edits goes through line by line: some checks look at when the tokens arrive."""
        f = self.fault
        sent, changed = self._apply(f and f.request, copy.deepcopy(body), handler.path)
        with self.lock:
            self.seen += 1
            self.changed += changed
        req = urllib.request.Request(self.target + handler.path, data=json.dumps(sent).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                handler.send_response(r.status)
                handler.send_header("Content-Type", r.headers.get("Content-Type", "text/event-stream"))
                handler.end_headers()
                for line in r:
                    handler.wfile.write(line)
                    handler.wfile.flush()
        except urllib.error.HTTPError as e:
            handler.reply(e.code, e.read())

    def handle(self, path: str, body: dict | list):
        f = self.fault
        sent, c1 = self._apply(f and f.request, copy.deepcopy(body), path)
        c2 = False
        req = urllib.request.Request(self.target + path, data=json.dumps(sent).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data, status, ctype = r.read(), r.status, r.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as e:
            data, status, ctype = e.read(), e.code, "application/json"
        if f and status == 200 and isinstance(body, dict) and body.get("stream"):
            events, done = [], False
            for line in data.decode("utf-8").splitlines():
                if line.startswith("data:"):
                    if line[5:].strip() == "[DONE]":
                        done = True
                    else:
                        events.append(json.loads(line[5:]))
            events, c2 = self._apply(f.events, events, path, body)
            if done and f.no_done:
                done, c2 = False, True
            data = "".join("data: " + json.dumps(e, ensure_ascii=False) + "\n\n" for e in events).encode() + (b"data: [DONE]\n\n" if done else b"")
        elif f and status == 200 and f.response:
            reply = json.loads(data)
            if isinstance(reply, list):                     # several completions of one prompt
                done = [self._apply(f.response, x, path, body) for x in reply]
                reply, c2 = [x for x, _ in done], any(c for _, c in done)
            else:
                reply, c2 = self._apply(f.response, reply, path, body)
            data = json.dumps(reply, ensure_ascii=False).encode()
        with self.lock:
            self.seen += 1
            self.changed += c1 or c2
        return status, data, ctype


# ---- building blocks ------------------------------------------------------------------------------------------------

def param(name, change, when=lambda b: True, path=COMPLETION):
    """Change one request parameter if the request has it."""
    def hook(p, b):
        if p == path and name in b and when(b):
            b[name] = change(b[name])
    return hook


def drawn(b):
    """A request that draws many tokens (and does not ask for probabilities)."""
    return not b.get("n_probs") and b.get("n_predict", 0) >= 1000


def nudge(old, new):
    return lambda v: new if v == old else v


def choices(change):
    """Apply change(choice) to every choice of a chat reply."""
    def hook(p, b, r):
        if p == CHAT:
            for c in r["choices"]:
                change(c)
    return hook


def reply_field(path, change):
    def hook(p, b, r):
        if p == path:
            change(r)
    return hook


def on_text(name, field, change):
    """The same change to a text field of the message, streamed or not."""
    def plain(c):
        if c["message"].get(field):
            c["message"][field] = change(c["message"][field])

    def events(p, b, ev):
        if p != CHAT:
            return
        ds = [c["delta"] for e in ev for c in e["choices"] if c["delta"].get(field)]
        if ds:
            new = change("".join(d[field] for d in ds))
            ds[0][field] = new
            for d in ds[1:]:
                del d[field]
    return {"name": name, "response": choices(plain), "events": events}


def on_args(name, change):
    """The same change to the parsed arguments of every tool call, streamed or not."""
    def enc(s):
        return json.dumps(change(json.loads(s)), ensure_ascii=False)

    def plain(c):
        for t in c["message"].get("tool_calls") or []:
            t["function"]["arguments"] = enc(t["function"]["arguments"])

    def events(p, b, ev):
        calls = {}
        for t in stream_calls(ev):
            calls.setdefault(t["index"], []).append(t)
        for parts in calls.values():
            new = enc("".join(t["function"].get("arguments", "") for t in parts))
            for i, t in enumerate(parts):
                t["function"]["arguments"] = new if i == 0 else ""
    return {"name": name, "response": choices(plain), "events": events}


def stream_calls(ev):
    return [t for e in ev for c in e.get("choices", []) for t in c["delta"].get("tool_calls") or []]


def strings(change):
    return lambda args: {k: change(v) if isinstance(v, str) else v for k, v in args.items()}


def text_deltas(ev):
    return [i for i, e in enumerate(ev) if e.get("choices") and e["choices"][0]["delta"].get("content")]


def first_top(p, b, r):
    """The list of alternatives in the first probability record of a reply, if it has one."""
    rec = first_record(p, b, r)
    return (rec.get("top_logprobs") or rec.get("top_probs") or []) if rec else []


def first_record(p, b, r):
    if p == COMPLETION:
        return (r.get("completion_probabilities") or [None])[0]
    if p == CHAT:
        return ((r["choices"][0].get("logprobs") or {}).get("content") or [None])[0]


def messages(change):
    def hook(p, b):
        if "messages" in b:
            b["messages"] = change(b["messages"])
    return hook


def each_content(change):
    return messages(lambda ms: [dict(m, content=change(m["content"])) if isinstance(m.get("content"), str) else m for m in ms])


# ---- the faults ------------------------------------------------------------------------------------------------------

def _faults() -> list[Fault]:
    out: list[Fault] = []

    def add(name, area, what, groups=("actor",), **kw):
        out.append(Fault(name, area, what, groups, **kw))

    # sampling: every request
    dice = ("dice", "draw")
    add("top_k-plus-1", "sampling", "top_k is applied one too high", dice, request=param("top_k", lambda v: v + 1 if v else v))
    add("temperature-0.72", "sampling", "temperature 0.7 is applied as 0.72", dice, request=param("temperature", nudge(0.7, 0.72)))
    add("temperature-2.02", "sampling", "temperature 2 is applied as 2.02", dice, request=param("temperature", nudge(2.0, 2.02)))
    add("top_p-plus-0.02", "sampling", "top_p is applied 0.02 too high", dice, request=param("top_p", lambda v: v + 0.02 if v < 1 else v))
    add("top_p-minus-0.02", "sampling", "top_p is applied 0.02 too low", dice, request=param("top_p", lambda v: v - 0.02 if v < 1 else v))
    add("min_p-plus-0.01", "sampling", "min_p is applied 0.01 too high", dice, request=param("min_p", lambda v: v + 0.01 if v else v))
    add("min_p-minus-0.04", "sampling", "min_p is applied 0.04 too low", dice, request=param("min_p", lambda v: v - 0.04 if v > 0.04 else v))
    add("bias-scaled", "sampling", "a logit bias of -100 is applied as -30", dice,
        request=param("logit_bias", lambda v: [[t, x * 0.3] for t, x in v]))
    add("bias-ignored", "sampling", "logit_bias is ignored", dice, request=param("logit_bias", lambda v: []))
    add("repeat_penalty-on", "sampling", "a repeat penalty of 1.05 is active although the request says 1.0", dice,
        request=param("repeat_penalty", nudge(1.0, 1.05)))
    add("presence_penalty-on", "sampling", "a presence penalty of 0.1 is active although the request says 0", dice,
        request=param("presence_penalty", nudge(0.0, 0.1)))
    add("greedy-not-quite", "sampling", "temperature 0 is applied as 0.05", dice, request=param("temperature", nudge(0.0, 0.05)))
    add("seed-ignored", "sampling", "/completion ignores the seed", dice, request=param("seed", lambda v: 4294967295))
    add("chat-seed-ignored", "sampling", "chat completions ignores the seed", dice, request=param("seed", lambda v: 4294967295, path=CHAT))
    add("chat-temperature", "sampling", "chat completions applies temperature 1.0 as 1.5", dice, request=param("temperature", nudge(1.0, 1.5), path=CHAT))

    def order(p, b):
        if p == COMPLETION and drawn(b):
            b["samplers"] = ["penalties", "dry", "top_n_sigma", "temperature", "top_k", "typ_p", "top_p", "min_p", "xtc"]
    add("temperature-first", "sampling", "temperature runs before the cutting samplers when tokens are drawn", dice, request=order)

    # sampling: what is stated is right, what is drawn is not (full 10000 draws per law)
    full = {"draws": 10000}
    add("drawn-top_k-plus-1", "sampling", "tokens are drawn with top_k 4 although the stated probabilities use 3", dice,
        request=param("top_k", lambda v: v + 1 if v else v, drawn), **full)
    add("drawn-temperature-0.72", "sampling", "tokens are drawn at temperature 0.72 although the stated probabilities use 0.7", dice,
        request=param("temperature", nudge(0.7, 0.72), drawn), **full)
    add("drawn-temperature-0.8", "sampling", "tokens are drawn at temperature 0.8 although the stated probabilities use 0.7", dice,
        request=param("temperature", nudge(0.7, 0.8), drawn), **full)

    def relabel(p, b, r):
        if p == COMPLETION and drawn(b):
            n, text = 0, list(r["content"])
            for i, t in enumerate(r["tokens"]):
                if t == 24:                                     # "9", the least likely face
                    n += 1
                    if n % 5 == 0:
                        r["tokens"][i], text[i] = 16, "1"      # "1" is possible under every law of the suite
            r["content"] = "".join(text)
    add("drawn-tail-short", "sampling", "the least likely token is drawn 20% too rarely", dice, response=relabel, **full)

    def twice(p, b, r):
        if p == COMPLETION and drawn(b):
            t, c = r["tokens"], list(r["content"])
            for i in range(1, len(t), 2):
                t[i], c[i] = t[i - 1], c[i - 1]
            r["content"] = "".join(c)
    add("drawn-in-pairs", "sampling", "every random number is used twice, so tokens come in equal pairs", dice, response=twice, **full)

    def impossible(p, b, r):
        if p == COMPLETION and drawn(b):
            r["tokens"][1000] = 7
            r["content"] = r["content"][:1000] + "(" + r["content"][1001:]
    add("drawn-floor-token", "sampling", "one token in 2000 is a token of probability 4e-18", dice, response=impossible)

    # reported probabilities
    def logprob_off(p, b, r):
        for t in first_top(p, b, r)[3:4]:
            if "logprob" in t:
                t["logprob"] += 1e-3
    add("logprob-off-1e-3", "probabilities", "one reported log-probability is off by 1e-3", dice, response=logprob_off)

    def prob_off(p, b, r):
        for t in first_top(p, b, r)[:1]:
            if "prob" in t:
                t["prob"] += 1e-5
    add("prob-off-1e-5", "probabilities", "one probability stated after the samplers is off by 1e-5", dice, response=prob_off)

    def not_normalised(p, b, r):
        top = first_top(p, b, r)
        base = [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]
        if top and "prob" in top[0] and b.get("temperature") == 1.0:
            kept = sum(base[int(t["token"])] for t in top if t["token"].isdigit() and t["prob"] > 0)
            for t in top:
                t["prob"] *= kept
    add("not-renormalised", "probabilities", "the probabilities stated after a cut are not renormalised", dice, response=not_normalised)

    def drop_face(p, b, r):
        top = first_top(p, b, r)
        if len(top) > 1:
            top[:] = [t for i, t in enumerate(top) if i != 1]
    add("record-dropped", "probabilities", "the second most likely token is missing from the list of alternatives", dice, response=drop_face)

    def one_fewer(p, b, r):
        top = first_top(p, b, r)
        if len(top) == 12:
            top.pop()
    add("alternatives-one-short", "probabilities", "11 alternatives are returned when 12 were asked for", dice, response=one_fewer)

    def unsorted(p, b, r):
        first_top(p, b, r).reverse()
    add("alternatives-unsorted", "probabilities", "the alternatives are listed from least to most likely", dice, response=unsorted)

    def displaced(p, b, r):
        if p == CHAT and b.get("top_logprobs", 0) > 1:
            for rec in (r["choices"][0].get("logprobs") or {}).get("content") or []:
                top = rec["top_logprobs"]
                if all(t["token"] != rec["token"] for t in top):
                    top[:] = [{k: rec[k] for k in ("token", "logprob", "bytes") if k in rec}] + top[:-1]
    add("alternative-displaced", "probabilities", "a drawn token that is not among the most likely takes the place of one that is (vLLM issue 72314)", dice, response=displaced)

    def records(change):
        def hook(p, b, r):
            recs = r.get("completion_probabilities") or [] if p == COMPLETION else \
                [x for c in r["choices"] for x in (c.get("logprobs") or {}).get("content") or []] if p == CHAT else []
            for x in recs:
                change(x)
        return hook

    def own(x):
        for k in ("logprob", "prob"):
            if k in x:
                x[k] = x[k] - 0.5 if k == "logprob" else x[k] / 2
    add("own-logprob-wrong", "probabilities", "the log-probability of the generated token itself is off by 0.5; its alternatives are right",
        ("dice", "mirror"), response=records(own))
    add("record-token-text", "probabilities", "the token text of every probability record is wrong ('?'); ids and alternatives are right", ("dice", "mirror"),
        response=records(lambda x: x.update(token="?")))
    add("record-bytes", "probabilities", "the bytes of every probability record are wrong; ids, text and alternatives are right", ("dice", "mirror"),
        response=records(lambda x: x.update(bytes=[63])))
    def other_ids(p, b, r):
        for t in first_top(p, b, r):
            t["id"] += 1
    add("record-ids-alternatives", "probabilities", "the ids of the alternatives are off by one; their text is right", dice, response=other_ids)

    def record_lost(c):
        recs = (c.get("logprobs") or {}).get("content") or []
        if len(recs) > 4:
            del recs[3]
    add("logprob-record-lost", "probabilities", "a chat reply has no probability record for its fourth token", ("mirror",), response=choices(record_lost))

    # text
    add(area="text", what="the last character of the content is missing", **on_text("content-cut", "content", lambda s: s[:-1]))
    def blank_plain(c):
        if c["message"].get("reasoning_content") and c["message"].get("content"):
            c["message"]["content"] = "\n\n" + c["message"]["content"]

    def blank_stream(p, b, ev):
        t = text_deltas(ev) if p == CHAT else []
        if t and any(c["delta"].get("reasoning_content") for e in ev for c in e["choices"]):
            d = ev[t[0]]["choices"][0]["delta"]
            d["content"] = "\n\n" + d["content"]
    add("content-blank-after-think", "text", "the blank line between </think> and the answer stays in the content",
        response=choices(blank_plain), events=blank_stream)
    add(area="text", what="two line ends are put in front of every content",
        **on_text("content-blank-lines", "content", lambda s: "\n\n" + s))
    add(area="text", what="the reasoning text gets a leading blank line and two trailing spaces",
        **on_text("reasoning-padded", "reasoning_content", lambda s: "\n\n" + s + "  "))

    def think_inline(c):
        m = c["message"]
        if m.get("reasoning_content"):
            m["content"] = "<think>\n" + m.pop("reasoning_content") + "</think>\n\n" + (m.get("content") or "")
    add("reasoning-in-content", "text", "the reasoning is left in the content (non-streamed)", response=choices(think_inline))

    def think_inline_stream(p, b, ev):
        for e in ev:
            for c in e.get("choices", []):
                if "reasoning_content" in c["delta"]:
                    c["delta"]["content"] = c["delta"].pop("reasoning_content")
    add("reasoning-in-content-stream", "text", "the reasoning arrives as content (streamed)", events=think_inline_stream)
    add(area="text", what="leading spaces are stripped from string arguments", **on_args("argument-lstrip", strings(str.lstrip)))
    add(area="text", what="trailing white space is stripped from string arguments", **on_args("argument-rstrip", strings(str.rstrip)))
    add(area="text", what="string arguments are escaped twice", **on_args("argument-escaped-twice", strings(lambda s: json.dumps(s, ensure_ascii=False)[1:-1])))
    add(area="text", what="string arguments that are empty are left out", **on_args("argument-empty-dropped", lambda a: {k: v for k, v in a.items() if v != ""}))
    add(area="text", what="a boolean argument arrives as the number 0 or 1",
        **on_args("argument-bool-as-int", lambda a: {k: int(v) if isinstance(v, bool) else v for k, v in a.items()}))
    add(area="text", what="an integer argument arrives as a float (420 as 420.0)",
        **on_args("argument-int-as-float", lambda a: {k: float(v) if type(v) is int else v for k, v in a.items()}))
    add(area="text", what="an integer argument arrives as a string",
        **on_args("argument-int-as-string", lambda a: {k: str(v) if type(v) is int else v for k, v in a.items()}))

    def swap_calls(c):
        (c["message"].get("tool_calls") or []).reverse()
    add("tool-calls-reversed", "text", "two tool calls are returned in the wrong order (non-streamed)", response=choices(swap_calls))

    def lost_call(c):
        if len(c["message"].get("tool_calls") or []) > 1:
            c["message"]["tool_calls"].pop()
    add("tool-call-lost", "text", "the second of two tool calls is lost (non-streamed)", response=choices(lost_call))

    def stop_shown(p, b, r):
        if p == CHAT and b.get("stop"):
            for c in r["choices"]:
                c["message"]["content"] += b["stop"][0]
    add("stop-string-kept", "text", "the stop string is left at the end of the content (non-streamed)", response=stop_shown)

    # streams
    def event_edit(pick, change):
        def hook(p, b, ev):
            i = pick(ev) if p == CHAT else None
            return change(ev, i) if i is not None else None
        return hook

    def second(ev):
        t = text_deltas(ev)
        return t[1] if len(t) > 1 else None
    add("delta-dropped", "stream", "one streamed content delta is lost", events=event_edit(second, lambda ev, i: ev[:i] + ev[i + 1:]))
    add("delta-doubled", "stream", "one streamed content delta is sent twice", events=event_edit(second, lambda ev, i: ev[:i] + [ev[i]] + ev[i:]))
    add("delta-swapped", "stream", "two streamed content deltas arrive in the wrong order",
        events=event_edit(second, lambda ev, i: ev[:i - 1] + [ev[i], ev[i - 1]] + ev[i + 1:]))

    def args_delta(ev):
        t = [i for i, e in enumerate(ev) if e.get("choices") and e["choices"][0]["delta"].get("tool_calls")]
        return t[2] if len(t) > 2 else None
    add("arguments-delta-dropped", "stream", "one streamed piece of the tool arguments is lost", events=event_edit(args_delta, lambda ev, i: ev[:i] + ev[i + 1:]))
    add("native-delta-dropped", "stream", "one event of a streamed /completion is lost", dice,
        events=lambda p, b, ev: ev[:5] + ev[6:] if p == COMPLETION else None)

    def broken_chars(p, b, ev):
        for e in ev:
            for c in e.get("choices", []):
                if c["delta"].get("content"):
                    c["delta"]["content"] = c["delta"]["content"].replace("\N{TEST TUBE}", "\ufffd\ufffd")
    add("utf8-split", "stream", "a character split over two tokens is streamed as replacement characters", events=broken_chars)

    def one_index(p, b, ev):
        for t in stream_calls(ev):
            t["index"] = 0
    add("stream-call-index", "stream", "both streamed tool calls carry index 0", events=one_index)

    def name_again(p, b, ev):
        names = {}
        for t in stream_calls(ev):
            t["function"]["name"] = names.setdefault(t["index"], t["function"].get("name"))
    add("stream-name-repeated", "stream", "every streamed piece of a tool call repeats the function name", events=name_again)

    def finish_lost(p, b, ev):
        for e in ev:
            for c in e.get("choices", []):
                c["finish_reason"] = None
    add("stream-finish-missing", "stream", "no streamed chunk carries a finish_reason", events=finish_lost)

    def finish_early(p, b, ev):
        if p == CHAT:
            last = next(c["finish_reason"] for e in reversed(ev) for c in e.get("choices", []) if c.get("finish_reason"))
            ev[1]["choices"][0]["finish_reason"] = last
    add("stream-finish-early", "stream", "finish_reason is already set on the second chunk, before the content has ended", events=finish_early)

    def one_chunk(p, b, ev):
        for field in ("content", "reasoning_content"):
            ds = [c["delta"] for e in ev for c in e.get("choices", []) if c["delta"].get(field)]
            if len(ds) > 1:
                ds[-1][field] = "".join(d[field] for d in ds)
                for d in ds[:-1]:
                    del d[field]
    add("stream-not-streamed", "stream", "the text arrives in one piece at the end instead of as it is generated", events=one_chunk)

    def role_lost(p, b, ev):
        for e in ev:
            for c in e.get("choices", []):
                c["delta"].pop("role", None)
    add("stream-role-missing", "stream", "no streamed delta carries the role", events=role_lost)
    add("stream-done-missing", "stream", "the stream ends without data: [DONE]", no_done=True)
    add("stream-error-event", "stream", "a streamed reply contains an error event", dice + ("actor",),
        events=lambda p, b, ev: ev + [{"error": {"code": 500, "message": "internal error", "type": "server_error"}}])

    # bookkeeping
    def usage(field):
        def change(r):
            r["usage"][field] += 1
        return reply_field(CHAT, change)
    add("prompt_tokens-plus-1", "bookkeeping", "usage.prompt_tokens is one too high", ("mirror",), response=usage("prompt_tokens"))
    add("completion_tokens-plus-1", "bookkeeping", "usage.completion_tokens is one too high", ("mirror",), response=usage("completion_tokens"))
    add("total_tokens-plus-1", "bookkeeping", "usage.total_tokens is one too high", ("mirror",), response=usage("total_tokens"))
    add("cached_tokens-wrong", "bookkeeping", "usage.prompt_tokens_details.cached_tokens is larger than the prompt", ("actor", "mirror"),
        response=reply_field(CHAT, lambda r: r["usage"]["prompt_tokens_details"].update(cached_tokens=r["usage"]["prompt_tokens"] + 1)))
    add("native-counts-plus-1", "bookkeeping", "tokens_evaluated and tokens_predicted of /completion are one too high", ("dice", "mirror"),
        response=reply_field(COMPLETION, lambda r: r.update(tokens_evaluated=r["tokens_evaluated"] + 1, tokens_predicted=r["tokens_predicted"] + 1)))
    add("native-stop-type", "bookkeeping", "/completion says it stopped at an end token when it hit the length limit", ("dice", "mirror"),
        response=reply_field(COMPLETION, lambda r: r.update(stop_type={"limit": "eos"}.get(r["stop_type"], r["stop_type"]))))
    add("native-one-token-short", "bookkeeping", "/completion generates one token fewer than n_predict", dice,
        request=param("n_predict", lambda v: v - 1, lambda b: b["n_predict"] > 1))
    add("max_tokens-plus-1", "bookkeeping", "chat completions generates one token more than max_tokens", request=param("max_tokens", lambda v: v + 1, path=CHAT))

    def indexes(change):
        def hook(p, b, r):
            if p == CHAT and len(r["choices"]) == 2:
                change(r["choices"])
        return hook
    add("choice-indexes-swapped", "bookkeeping", "the two choices of n = 2 carry each other's index", ("dice", "actor"),
        response=indexes(lambda c: (c[0].update(index=1), c[1].update(index=0))))
    add("choice-index-twice", "bookkeeping", "both choices of n = 2 carry index 0", ("dice", "actor"), response=indexes(lambda c: c[1].update(index=0)))
    add("choice-repeated", "bookkeeping", "the second choice of n = 2 is a copy of the first", ("dice", "actor"),
        response=indexes(lambda c: c[1].update(message=copy.deepcopy(c[0]["message"]))))

    def finish(old, new):
        def plain(c):
            if c["finish_reason"] == old:
                c["finish_reason"] = new

        def events(p, b, ev):
            for e in ev:
                for c in e.get("choices", []):
                    plain(c)
        return {"response": choices(plain), "events": events}
    add("finish-tool_calls-as-stop", "bookkeeping", "finish_reason is stop for a tool call", **finish("tool_calls", "stop"))
    add("finish-length-as-stop", "bookkeeping", "finish_reason is stop when max_tokens was reached", **finish("length", "stop"))
    add("finish-stop-as-length", "bookkeeping", "finish_reason is length for a reply that ended by itself", **finish("stop", "length"))

    def ids(new):
        def plain(c):
            for t in c["message"].get("tool_calls") or []:
                new(t)

        def events(p, b, ev):
            for t in stream_calls(ev):
                if "id" in t:
                    new(t)
        return {"response": choices(plain), "events": events}
    add("tool-ids-equal", "bookkeeping", "all tool calls carry the same id", **ids(lambda t: t.update(id="call_0")))
    add("tool-ids-missing", "bookkeeping", "tool calls carry no id", **ids(lambda t: t.pop("id")))
    add("tool-type-missing", "bookkeeping", "tool calls carry no type", **ids(lambda t: t.pop("type", None)))

    stale: dict = {}
    lock = threading.Lock()

    def mixed_up(p, b, r):
        if p == COMPLETION and "cache_prompt" not in b:
            with lock:
                n = stale["n"] = stale.get("n", 0) + 1
                before, stale["r"] = stale.get("r"), copy.deepcopy(r)
            if n % 20 == 0:
                return before
    add("replies-mixed-up", "bookkeeping", "one parallel request in 20 gets another request's reply", ("mirror",), response=mixed_up)

    def cache_stale(p, b):
        if p == COMPLETION and "cache_prompt" not in b and len(b["prompt"]) > 45:
            b["prompt"][-30] = 1000 if b["prompt"][-30] != 1000 else 1001
    add("cache-one-token-stale", "bookkeeping", "with the prompt cache on, one token of a longer prompt is a stale one", ("mirror",), request=cache_stale)

    # prompt
    mir = ("mirror",)
    add("prompt-rstrip", "prompt", "trailing white space of every message is trimmed", mir, request=each_content(str.rstrip))
    add("prompt-lstrip", "prompt", "leading white space of every message is trimmed", mir, request=each_content(str.lstrip))
    add("prompt-crlf", "prompt", "CR LF in a message becomes LF", mir, request=each_content(lambda s: s.replace("\r\n", "\n")))
    add("prompt-nfd", "prompt", "accented letters of a message are taken apart", mir, request=each_content(lambda s: unicodedata.normalize("NFD", s)))
    add("prompt-tab-as-space", "prompt", "a tab in a message becomes a space", mir, request=each_content(lambda s: s.replace("\t", " ")))
    add("prompt-newline-added", "prompt", "a newline is added to the last message", mir,
        request=messages(lambda ms: ms[:-1] + [dict(ms[-1], content=ms[-1]["content"] + "\n")]))
    add("prompt-system-dropped", "prompt", "the system message is dropped", mir, request=messages(lambda ms: [m for m in ms if m["role"] != "system"]))
    add("prompt-first-turn-dropped", "prompt", "the oldest turns of a longer conversation are dropped", mir, request=messages(lambda ms: ms[2:] if len(ms) > 2 else ms))
    add("prompt-tool-results-dropped", "prompt", "earlier tool calls and tool results are left out of the prompt", mir,
        request=messages(lambda ms: [{k: v for k, v in m.items() if k != "tool_calls"} for m in ms if m["role"] != "tool"]))
    add("prompt-history-reasoning-dropped", "prompt", "reasoning_content of earlier assistant turns is dropped", mir,
        request=messages(lambda ms: [{k: v for k, v in m.items() if k != "reasoning_content"} for m in ms]))

    def no_generation_prompt(p, b):
        if p == CHAT:
            b["add_generation_prompt"] = False
    add("prompt-no-generation-prompt", "prompt", "the opening of the assistant's turn is missing from the prompt", mir, request=no_generation_prompt)

    def tools(change):
        def hook(p, b):
            if b.get("tools"):
                b["tools"] = change(b["tools"])
        return hook

    def deep(change):
        def walk(x):
            return {k: walk(v) for k, v in x.items()} if isinstance(x, dict) else [walk(v) for v in x] if isinstance(x, list) else change(x) if isinstance(x, str) else x
        return walk
    add("tools-keys-sorted", "prompt", "the keys of tool definitions are put in alphabetical order", mir,
        request=tools(lambda t: json.loads(json.dumps(t, sort_keys=True))))
    add("tools-html-escaped", "prompt", "< > & ' in tool definitions are written as \\u003c and so on", mir,
        request=tools(deep(lambda s: "".join(f"\\u{ord(c):04x}" if c in "<>&'" else c for c in s))))
    add("tools-ascii-escaped", "prompt", "non-ASCII text in tool definitions is written as \\u escapes", mir,
        request=tools(deep(lambda s: "".join(f"\\u{ord(c):04x}" if ord(c) > 126 else c for c in s))))
    add("tools-second-dropped", "prompt", "only the first of several tool definitions reaches the server", mir + ("actor",), request=tools(lambda t: t[:1]))

    def bos_text(p, b):
        if p == COMPLETION and isinstance(b["prompt"], str):
            b["prompt"] = "<|endoftext|>" + b["prompt"]
    add("text-prompt-bos", "prompt", "an extra begin token is put in front of a text prompt given to /completion", ("actor", "dice"), request=bos_text)

    def first_lost(p, b):
        if p == COMPLETION and isinstance(b["prompt"], list) and len(b["prompt"]) > 1:
            b["prompt"] = b["prompt"][1:]
    add("token-prompt-first-lost", "prompt", "the first token of a token-list prompt is lost", ("mirror",), request=first_lost)

    # things only a request the suite does not send would show
    def stream_usage(p, b, ev):
        for e in ev:
            if e.get("usage"):
                e["usage"]["prompt_tokens"] += 1
    add("stream-usage-wrong", "bookkeeping", "usage.prompt_tokens in the last streamed chunk is one too high", events=stream_usage)

    def stream_logprobs(p, b, ev):
        for e in ev:
            for c in e.get("choices", []):
                c.pop("logprobs", None)
    add("stream-logprobs-lost", "probabilities", "streamed chunks carry no probability records", events=stream_logprobs)

    def later_records(p, b, r):
        for x in (r.get("completion_probabilities") or [])[1:]:
            x["top_logprobs"] = x.get("top_logprobs", [])[:1]
        if p == CHAT:
            for c in r["choices"]:
                for x in ((c.get("logprobs") or {}).get("content") or [])[1:]:
                    for t in x["top_logprobs"]:
                        t["logprob"] -= 1.0
    add("later-logprobs-wrong", "probabilities", "alternatives are right for the first generated token and off by 1.0 for every later one", ("dice", "mirror"),
        response=later_records)
    _on_the_later_instruments(add)
    return out


def _on_the_later_instruments(add):
    """Faults for the groups on experts, hybrid state, sliding windows, kept state and adapters. Those on `arguments` reach
    into the engine; the others make requests and replies look as they would if the engine had the fault."""
    lock, memory = threading.Lock(), {}

    def ids(b, least=2):
        return isinstance(b, dict) and isinstance(b.get("prompt"), list) and len(b["prompt"]) >= least and isinstance(b["prompt"][0], int)

    def other(t):
        return 1000 if t != 1000 else 1001

    # experts
    def experts(k):
        return lambda args: args if "--override-kv" in args else (*args, "--override-kv", f"llama.expert_used_count=int:{k}")
    moe = {"groups": ("moe", "moedraw"), "on": ("moe",)}
    add("experts-one", "experts", "the engine runs one expert per token instead of two", arguments=experts(1), **moe)
    add("experts-three", "experts", "the engine runs three experts per token instead of two", arguments=experts(3), **moe)

    def gate_late(p, b):
        if p == COMPLETION and ids(b):
            b["prompt"][-1] = b["prompt"][-2]
    add("experts-of-token-before", "experts", "the experts after a prompt are those of the token before the last one", request=gate_late, **moe)

    def long_batch(p, b, r):
        if p == COMPLETION and ids(b, 513):
            for t in first_top(p, b, r)[2:3]:
                t["logprob"] += 1e-3
    add("experts-long-prompt", "experts", "after a prompt of more than one batch, one log-probability is off by 1e-3", response=long_batch, **moe)

    def records_late(p, b, r):
        recs = r.get("completion_probabilities") or [] if p == COMPLETION else []
        tops = [x["top_logprobs"] for x in recs]
        for x, top in zip(recs[1:], tops):
            x["top_logprobs"] = top
    add("experts-records-late", "experts", "from the second token on, the alternatives listed are those of the token before", response=records_late, **moe)

    def drawn_late(p, b, r):
        if p == COMPLETION and drawn(b):
            t = r["tokens"]
            for i in range(0, len(t) - 1, 10):
                t[i], t[i + 1] = t[i + 1], t[i]
    add("experts-drawn-late", "experts", "one pair of drawn tokens in five arrives in the wrong order; what is stated is right", response=drawn_late,
        groups=("moedraw",), on=("moe",))

    # windows
    def window(size):
        return lambda args: (*args, "--override-kv", f"olmo2.attention.sliding_window=int:{size}")
    win = {"groups": ("window",), "on": ("window",)}
    add("window-31", "window", "the window is one position too small", arguments=window(31), **win)
    add("window-33", "window", "the window is one position too large", arguments=window(33), **win)
    add("window-off", "window", "the windowed layers see everything", arguments=window(100000), **win)

    # Under --swa-full llama.cpp b13642 saves a state without its older windowed cells and takes it up as whole (known/,
    # window.swa-full.*). Given to servers that are to run without it, the option puts this fault into the engine itself. With
    # a build that no longer has the bug it changes nothing, and the fault would count as missed.
    def lacking(args):
        return (*args, "--swa-full") if "--slot-save-path" in args and "--swa-full" not in args else args
    add("restore-lacks-cells", "window", "a slot restored from a file lacks cells that the windowed layers still have to see", arguments=lacking, **win)

    # state kept between tokens and between requests
    def one_stale(p, b):
        if p == COMPLETION and ids(b, 46) and b.get("cache_prompt"):
            b["prompt"][-30] = other(b["prompt"][-30])
    add("window-cache-stale", "window", "with the prompt cache on, one position that a windowed layer still sees is stale", request=one_stale, **win)
    hybrid = {"groups": ("hybrid",), "on": ("hybrid",)}
    add("hybrid-cache-stale", "state", "with the prompt cache on, a convolution works on from one stale token", request=one_stale, **hybrid)

    def left_over(p, b):
        if p == COMPLETION and ids(b, 1) and not b.get("cache_prompt"):
            with lock:
                before, memory["prompt"] = memory.get("prompt"), b["prompt"][-2:]
            if before and len(b["prompt"]) < 200:
                b["prompt"] = before + b["prompt"]

    def left_over_counts(p, b, r):
        if p == COMPLETION and ids(b, 1) and "tokens_evaluated" in r:
            r["tokens_evaluated"] = len(b["prompt"])
    add("hybrid-state-left-over", "state", "a short prompt starts from the convolution state of the prompt before it", request=left_over, response=left_over_counts, **hybrid)

    def restored(p, b):
        if p.startswith("/slots/") and "restore" in p:
            with lock:
                memory["restored"] = True
        elif p == COMPLETION and ids(b, 100):
            with lock:
                now, memory["restored"] = memory.get("restored"), False
            if now:
                b["prompt"][60] = other(b["prompt"][60])
    add("restore-stale", "state", "a restored slot holds one wrong token", request=restored, groups=("state", "hybrid", "window"), on=("actor", "hybrid", "window"))

    def after_shift(p, b, r):
        if p == COMPLETION and r.get("truncated") and len(r.get("tokens") or []) > 700:
            r["tokens"][600] = other(r["tokens"][600])
    add("shift-one-wrong", "state", "one token after a context shift is wrong", response=after_shift, groups=("hybrid", "window"), on=("hybrid", "window"))

    def refused(p, b, r):
        t = r.get("timings") or {} if p == COMPLETION else {}
        if t.get("draft_n", 0) > t.get("draft_n_accepted", 0) and len(r.get("tokens") or []) > 150:
            r["tokens"][150] = r["tokens"][149]
    add("draft-refused-kept", "state", "one refused draft token stays in the reply", response=refused, groups=("state", "hybrid"), on=("walk", "hybrid"))

    # adapters
    ada = {"groups": ("adapter",)}

    def lora(change, when=lambda b: True, path=COMPLETION):
        def hook(p, b):
            if p == path and isinstance(b, dict) and b.get("lora") and when(b):
                b["lora"] = change(b["lora"])
        return hook

    def without(when=lambda b: True, path=COMPLETION):
        def hook(p, b):
            if p == path and isinstance(b, dict) and when(b):
                b.pop("lora", None)
        return hook

    def everywhere(change):
        def hook(p, b):
            if p == "/lora-adapters":
                return change(b)
            if isinstance(b, dict) and b.get("lora"):
                b["lora"] = change(b["lora"])
        return hook
    add("lora-request-ignored", "adapter", "the lora field of a completion is ignored", request=without(), **ada)
    add("lora-chat-ignored", "adapter", "the lora field of a chat request is ignored", request=without(path=CHAT), **ada)
    add("lora-drawn-without", "adapter", "tokens are drawn without the request's adapters; what is stated is right", request=without(drawn), **ada)
    add("lora-scale-1.02", "adapter", "every scale is applied 2% too high", request=everywhere(lambda v: [{**a, "scale": a["scale"] * 1.02} for a in v]), **ada)
    add("lora-ids-swapped", "adapter", "adapters 0 and 1 take each other's scale", on=("dice", "walk"),
        request=everywhere(lambda v: [{**a, "id": 1 - a["id"]} for a in v] if len(v) == 2 else v), **ada)
    add("lora-unlisted-on", "adapter", "an adapter that a request does not list is applied at 0.1", on=("dice",),
        request=lora(lambda v: v + [{"id": 1 - v[0]["id"], "scale": 0.1}] if len(v) == 1 else v), **ada)
    add("lora-post-first-only", "adapter", "POST /lora-adapters applies the first entry only", request=lambda p, b: b[:1] if p == "/lora-adapters" else None, **ada)

    def scale_before(p, b):
        if p == COMPLETION and isinstance(b, dict) and b.get("lora") and b.get("cache_prompt"):
            with lock:
                before, memory["lora"] = memory.get("lora"), copy.deepcopy(b["lora"])
            b["lora"] = before or b["lora"]
    add("lora-cache-stale", "adapter", "with the prompt cache on, a request runs at the scale of the request before it", request=scale_before, **ada)
    add("lora-scaled-as-1", "adapter", "--lora-scaled applies the adapter at scale 1", on=("dice",),
        arguments=lambda args: tuple(a.rsplit(":", 1)[0] + ":1.0" if i and args[i - 1] == "--lora-scaled" else a for i, a in enumerate(args)), **ada)
    add("control-sign", "adapter", "a control vector at scale -1 is applied at scale 1", on=("actor",),
        arguments=lambda args: tuple(a.rsplit(":", 1)[0] + ":1" if i and args[i - 1] == "--control-vector-scaled" else a for i, a in enumerate(args)), **ada)

    def no_range(args):
        i = args.index("--control-vector-layer-range") if "--control-vector-layer-range" in args else None
        return args if i is None else args[:i] + args[i + 3:]
    add("control-range-ignored", "adapter", "--control-vector-layer-range is ignored", on=("actor",), arguments=no_range, **ada)

    # what a grammar or a schema lets through, and the two endpoints that turn their requests into chat requests
    def one_more(schema):
        return {**schema, "maximum": schema["maximum"] + 1} if "maximum" in schema else schema

    def without(path, *names):
        return lambda p, b: {k: v for k, v in b.items() if k not in names} if p.startswith(path) else None
    add("schema-maximum-plus-1", "schema", "a schema's maximum is applied one too high", ("schema",), request=param("json_schema", one_more))
    add("grammar-ignored", "schema", "a request's grammar is ignored", ("schema",), request=without(COMPLETION, "grammar"))
    add("n_keep-minus-1", "state", "a context shift keeps one token less than n_keep", ("state",), request=param("n_keep", lambda v: v - 1 if v > 0 else v))
    add("messages-sampling-dropped", "endpoints", "/v1/messages ignores temperature and top_p", ("api",), request=without("/v1/messages", "temperature", "top_p"))
    add("responses-instructions-dropped", "endpoints", "/v1/responses ignores the instructions", ("api",), request=without("/v1/responses", "instructions"))


FAULTS = _faults()
