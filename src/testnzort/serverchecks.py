"""Further checks of llama.cpp's server: what its options, reply fields and request forms promise.

The cases are in `servercases.py`, the reference samplers in `samplerlaws.py`, the reference for grammars in `gbnf.py`. The
groups of `suite.py` start a server of their own; the functions here add to a group and start another.
"""
from __future__ import annotations

import concurrent.futures as cf
import copy
import itertools
import json
import math
import re
import unicodedata

import numpy as np

from . import instruments as I
from . import samplerlaws as R
from . import servercases as C
from . import suite as S
from .actor import Actor
from .cases import cases_for
from .chat import render
from .gbnf import Grammar
from .llamacpp import NEUTRAL, HttpError, assemble_stream, message_view

STATED_TOL = 1e-5        # stated probabilities against a law of samplerlaws.py
CONSTRAINED_TOL = 2e-4   # the same under a grammar, where the raised tokens' weights are rounded too
SLOTS = 4


def at_once(fn, items) -> list:
    with cf.ThreadPoolExecutor(SLOTS) as ex:
        return list(ex.map(fn, items))


# ---- dice: the less common samplers -------------------------------------------------------------------------------

class Dice:
    """The dice behind a server, with its whole vocabulary as logits for samplerlaws.py."""

    def __init__(self, run, srv):
        self.srv, self.F = srv, S.Faces(run)
        self.D = np.full(run.fam.vocab, math.log(self.F.base.floor_each))
        self.D[self.F.ids] = np.log(self.F.base.faces)
        self.name = dict(zip(self.F.ids, self.F.text))

    def ask(self, prompt="x", n=1, seed=1, **params):
        body = self.srv.completion_body(prompt, n_predict=n, n_probs=14, post_sampling_probs=True, seed=seed, return_tokens=True, **params)
        r = self.srv.post("/completion", body)
        return r["completion_probabilities"], r["tokens"], body

    def shown(self, p) -> dict:
        return {self.name.get(t, t): round(float(v), 6) for t, v in p.items() if v > 5e-7}

    def law_of(self, x) -> dict:
        p = R.softmax(x)
        return {t: p[t] for t in self.F.ids}

    def faults(self, record, x) -> list[str]:
        """One record of the probabilities after the samplers, against a state of the reference."""
        want = R.softmax(x)
        got = {t["id"]: t["prob"] for t in record["top_probs"]}
        bad = [f"{self.name.get(t, t)!r}: {got.get(t, 0.0):.6f}, the law says {want[t]:.6f}" for t in dict.fromkeys(self.F.ids + list(got)) if abs(got.get(t, 0.0) - want[t]) > STATED_TOL]
        if not x[record["id"]] > R.GONE:
            bad.append(f"token {record['id']} was drawn, which the law removes")
        return bad


def dice_more(run):
    if not run.profile.native:
        return
    with run.server("dice", slots=1, ctx=4096, tag="-more") as srv:
        dice = Dice(run, srv)

        def stated(cid, title, params, law, prompt):
            x = law()
            records, _, body = dice.ask(prompt or "x", **params)
            run.judge(f"dice.stated.{cid}", title, dice.faults(records[0], x), expected=dice.shown(dice.law_of(x)),
                      observed=dice.shown({t["id"]: t["prob"] for t in records[0]["top_probs"]}), request=body)

        one = lambda ch: run.fam.encode(ch)[0]
        for cid, title, params, law, prompt in C.sampler_cases(R, dice.D, dice.F.ids, one):
            run.attempt(f"dice.stated.{cid}", title, lambda c=(cid, title, params, law, prompt): stated(*c))


# ---- mirror: more prompt forms, and the tokenizer over its whole vocabulary ---------------------------------------

DEFAULTS = {"enable_thinking": True, "preserve_thinking": True, "clear_thinking": False}      # the server's documented defaults


def reference(fam, body: dict) -> str:
    """The family's template on this request. As in transformers, a key whose value is null is not there."""
    messages = [{k: v for k, v in m.items() if v is not None} for m in S._for_template(body["messages"])]
    if fam.name != "gpt-oss":                    # llama.cpp gives the developer's message to other templates as the system's
        messages = [{**m, "role": "system"} if m["role"] == "developer" else m for m in messages]
    return render(fam, messages, tools=body.get("tools"), add_generation_prompt=body.get("add_generation_prompt", True),
                  **{**DEFAULTS, **body.get("chat_template_kwargs", {})})


def assistant_header(fam) -> str:
    """What the template writes to open the assistant's turn, whatever follows: the part that a generation prompt and a
    finished turn have in common, in whole tokens."""
    closed = render(fam, [C._U], add_generation_prompt=False)
    opened = [render(fam, [C._U]), render(fam, [C._U], enable_thinking=False), render(fam, [C._U, C._a("Yes.")], add_generation_prompt=False)]
    if not all(t.startswith(closed) for t in opened):
        raise ValueError("the template writes the turns before the assistant's differently")
    common = []
    for ids in zip(*(fam.encode(t[len(closed):]) for t in opened)):
        if len(set(ids)) > 1:
            break
        common.append(ids[0])
    return fam.decode(common)


def bos_text(fam) -> str:
    return fam.decode([fam.bos]) if fam.bos is not None else ""


def rendered(srv, body) -> str:
    """The rendered prompt, or the error as text."""
    try:
        return srv.post("/apply-template", body)["prompt"]
    except HttpError as e:
        return f"HTTP {e.status}: {e.body[:900]}"


def prefilled(run, srv, cid, title, text):
    """The last message is the assistant's: its turn is opened and the message starts the reply."""
    fam = run.fam
    bos, header = bos_text(fam), assistant_header(fam)
    body = {"messages": [C._U, C._a(text)]}
    before = render(fam, [C._U], add_generation_prompt=False, **DEFAULTS).removeprefix(bos)
    got = rendered(srv, body).removeprefix(bos)
    bad = [] if got.startswith(before + header) else ["the prompt does not open the assistant's turn"]
    if not got.endswith(text):
        bad.append("the prompt does not end with the message")
    run.judge(cid, title, bad,
              expected=f"{before + header!r}, and the message {text!r} at the end", observed=got, request=body)


def tool_schema(run, srv, cid, title, schema, words):
    """The definition of a tool is accepted, and what it says of the parameter is in the prompt."""
    body = {"messages": [C._U], "tools": [C.fn({"level": schema})]}
    got = rendered(srv, body)
    bad = [got] if got.startswith("HTTP ") else [f"{w!r} is not in the prompt" for w in words if w not in got]
    run.judge(cid, title, bad, expected=f"a prompt that holds {words}", observed=got, request=body)


def text_received(run, srv, cid, title, text):
    """A text the publisher's tokenizer has no special token for: the model must get the publisher's ids."""
    fam = run.fam
    meta = run.manifest["instruments"]["actor"]["meta"]
    period, cycle = int(meta["period"]), {int(k): int(v) for k, v in meta["cycle"].items()}
    body = {"content": text}
    want, got = fam.encode(text), srv.post("/tokenize", body)["tokens"]
    bad = [] if got == want else [f"/tokenize gives {got}"]
    chat = {"messages": [{"role": "user", "content": text}]}
    n, m = srv.post("/v1/chat/completions/input_tokens", chat)["input_tokens"], len(fam.encode(reference(fam, chat)))
    if n != m:
        bad.append(f"the chat prompt has {n} tokens, not {m}")
    # filled up to exactly one period, so that the reply reads the prompt back from its first token
    start = ([fam.bos] if fam.config.get("add_bos_token") else []) + want
    fill = int(run.manifest["glyphs"]["fill"])
    whole = text + fam.decode([fill]) * (period - len(start))
    back = srv.completion(whole, n_predict=len(start), temperature=0.0, return_tokens=True)["tokens"]
    if back != I.mirror_expect(start + [fill] * (period - len(start)), len(start), period, cycle):
        bad.append("the model reads other tokens back")
    run.judge(cid, title, bad, expected=want, observed=got, request=body)


def mirror_more(run):
    if not run.profile.native:
        return
    fam, bos = run.fam, bos_text(run.fam)

    with run.server("actor", slots=SLOTS, ctx=4096, tag="-mirror-more") as srv:

        def same_as_reference(cid, title, body):
            try:
                want = reference(fam, body)
            except Exception as e:  # noqa: BLE001  the family's template refuses this conversation
                run.record(cid, title, S.INFO, note=f"not applicable: the family's template raises {type(e).__name__}: {e}"[:200])
                return
            got = rendered(srv, body)
            bad = [] if got in (want, want.removeprefix(bos)) else [f"the rendered text differs: {S._first_difference(want.removeprefix(bos), got)}"]
            if not bad:
                n = srv.post("/v1/chat/completions/input_tokens", body)["input_tokens"]
                if n != len(fam.encode(want)):
                    bad.append(f"the server counts {n} prompt tokens, the reference has {len(fam.encode(want))}")
            run.judge(cid, title, bad, expected=want, observed=got, request=body)

        def sweep(cid, title, texts):
            """Many short texts in one request, walled off from each other by the end-of-turn token."""
            wall, bad, batch = fam.eos_text, [], 400
            want = [e.ids for e in fam.tok.encode_batch(texts, add_special_tokens=False)]

            def one(k):
                got, parts = srv.post("/tokenize", {"content": wall.join(texts[k:k + batch])})["tokens"], [[]]
                for t in got:
                    if t == fam.eos:
                        parts.append([])
                    else:
                        parts[-1].append(t)
                if len(parts) != len(texts[k:k + batch]):
                    return [(repr(texts[k]) + " and the texts after it", len(texts[k:k + batch]), len(parts))]
                return [(x, w, p) for x, w, p in zip(texts[k:k + batch], want[k:k + batch], parts) if w != p]

            for found in at_once(one, range(0, len(texts), batch)):
                bad += found
            run.judge(cid, f"{title} ({len(texts)} texts)", [f"{len(bad)} differ, the first is {bad[0][0]!r}: {bad[0][2]}, not {bad[0][1]}"] if bad else [],
                      expected="the publisher's token ids", observed=bad[:20] or "all equal", request={"content": texts[:3]})

        def vocabulary():
            """Every entry of the vocabulary that is text by itself, at the start of a line and after a letter. Left out: text that
            Unicode composition would change (mirror.prompt.decomposed is about that) and names in angle brackets, since which of
            those are special is a question about the vocabulary's special tokens and not about splitting."""
            words = []
            for t in range(fam.vocab):
                w = fam.decode([t])
                if t not in fam.added_text and w and "\ufffd" not in w and not re.fullmatch(r"</?[^<>\s]+>", w) and all(unicodedata.is_normalized("NFC", x) for x in ("a" + w, "\n" + w)):
                    words.append(w)
            sweep("mirror.vocabulary", "every vocabulary entry is tokenized as the publisher's tokenizer does it", ["\n" + w for w in words] + ["a" + w for w in words])

        def classes():
            """Every string of one to three characters over one character per class that the split patterns tell apart."""
            chars = ["a", "s", "B", "É", "é", "中", "ǅ", "1", "²", "'", " ", "\t", "\n", "\r", "/", ".", "\u00a0", "😀", "\u200d"]
            texts = ["".join(c) for n in (1, 2, 3) for c in itertools.product(chars, repeat=n)]
            sweep("mirror.character-classes", "short strings of every mixture of character classes are split as the publisher's tokenizer does it", texts)

        def pieces():
            """The text of every token id, in blocks."""
            ids = [t for t in range(fam.vocab) if t not in fam.added_text]
            blocks = [ids[k:k + 2000] for k in range(0, len(ids), 2000)]
            got = at_once(lambda b: srv.post("/detokenize", {"tokens": b})["content"], blocks)
            wrong = [b[0] for b, g in zip(blocks, got) if g != fam.decode(b)]
            run.judge("mirror.detokenize", f"/detokenize gives the text of all {len(ids)} ordinary tokens", [f"{len(wrong)} of {len(blocks)} blocks differ, the first starts at token {wrong[0]}"] if wrong else [],
                      expected="the publisher's decoding", observed=wrong or "all equal", request={"tokens": blocks[0][:5]})

        title = "the rendered prompt equals the reference, as text and in its token count"
        for name, body in C.PROMPTS:
            run.attempt(f"mirror.prompt.{name}", title, lambda n=name, b=body: same_as_reference(f"mirror.prompt.{n}", title, b))
        body = {"messages": C.TIME_CALL + [{"role": "tool", "tool_call_id": "functions.get_time:0", "content": "12:30"}]}

        def tool_result():
            got = rendered(srv, body)
            run.judge("mirror.tool-result", "the text of a tool result is in the prompt", [] if "12:30" in got else ["the result 12:30 is not in the prompt"],
                      expected="a prompt that holds 12:30", observed=got, request=body)
        run.attempt("mirror.tool-result", "tool result", tool_result)
        t = "a last assistant message is the start of the reply: the prompt opens the assistant's turn and ends with it"
        run.attempt("mirror.prefill", t, lambda: prefilled(run, srv, "mirror.prefill", t, C.PREFILL))
        for name, what, schema, words in (("enum", "an enum of strings", {"type": "string", "enum": ["low", "high"]}, ["level", "low", "high"]),
                                          ("empty", "the empty schema", {}, ["level"])):
            t = f"a tool parameter with {what} is accepted and reaches the prompt"
            run.attempt(f"mirror.tool-schema.{name}", t, lambda a=(f"mirror.tool-schema.{name}", t, schema, words): tool_schema(run, srv, *a))
        t = "HTML in a message reaches the model as the publisher's tokenizer splits it"
        run.attempt("mirror.text.html", t, lambda: text_received(run, srv, "mirror.text.html", t, "<b>old</b> new"))
        run.attempt("mirror.character-classes", "character classes", classes)
        run.attempt("mirror.detokenize", "all tokens", pieces)
        run.attempt("mirror.vocabulary", "the whole vocabulary", vocabulary)


# ---- actor: stop strings, limits, reply fields and numbers ---------------------------------------------------------

def _byte_of() -> dict:
    """The byte that each character stands for in a vocabulary written in GPT-2's alphabet."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in plain]
    return {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(rest)}


class Script:
    """Raw scripts for /completion: a prompt of one period, as token ids, that makes the actor write exactly the wanted ids."""

    def __init__(self, fam, actor: Actor):
        self.fam, self.actor = fam, actor
        self.source = {v: k for k, v in actor.cycle.items()}
        self._bytes = _byte_of()

    def prompt(self, ids: list[int]) -> list[int]:
        a = self.actor
        if len(ids) > a.period:
            raise ValueError("the script is longer than a period")
        p = [self.source.get(t, t) for t in ids] + [a.fill] * (a.period - len(ids))
        if I.mirror_expect(p, len(ids), a.period, a.cycle) != list(ids):
            raise ValueError("the actor would not write this script")
        return p

    def bytes(self, t: int) -> bytes:
        """A token's own bytes, from the publisher's vocabulary. The end of the turn is not text."""
        if t in self.fam.added_text:
            return b"" if t == self.fam.eos else self.fam.added_text[t].encode()
        return bytes(self._bytes[ch] for ch in self.fam.tok.id_to_token(t))


def cut_reply(script: Script, ids: list[int], stops: list[str], limit: int) -> dict:
    """What a reply of these tokens is under stop strings and a token limit, from the tokens' own bytes: the text ends
    before the first stop string, and a stop string wins over the limit."""
    text = b""
    for n, t in enumerate(ids[:limit], 1):
        text += script.bytes(t)
        hits = [(at, s) for s in stops if s and (at := text.find(s.encode())) >= 0]
        if hits:
            at = min(a for a, _ in hits)
            return {"text": text[:at].decode("utf-8", "replace"), "end": "word", "words": {s for a, s in hits if a == at}, "tokens": n}
        if t == script.fam.eos:
            return {"text": text.decode("utf-8", "replace"), "end": "eos", "words": {""}, "tokens": n}
    return {"text": text.decode("utf-8", "replace"), "end": "limit", "words": {""}, "tokens": min(limit, len(ids))}


def _is_text(b: bytes) -> bool:
    try:
        b.decode()
        return True
    except UnicodeDecodeError:
        return False


def turn_text(fam, turn: dict, tools=None, **kw) -> str:
    """An assistant's turn as the family's template writes it after its generation prompt."""
    user = [{"role": "user", "content": "go"}]
    prompt = render(fam, user, tools=tools, **kw)
    bare = render(fam, user, tools=tools, add_generation_prompt=False, **kw)
    full = render(fam, user + [turn], tools=tools, add_generation_prompt=False, **kw)
    if full.startswith(prompt):
        reply = full[len(prompt):]
    else:                                       # the template writes a finished turn without the reasoning block it asks for
        reply = full[len(bare + assistant_header(fam)):].removeprefix("\n")
    reply = reply.rstrip("\n")
    for end in sorted(fam.turn_ends, key=len, reverse=True):
        if reply.endswith(end):
            return reply[:-len(end)]
    return reply


def empty_faults(v: dict) -> list[str]:
    """What is wrong with a message that should have nothing in it."""
    bad = ([f"content {v['content']!r}"] if v["content"] else []) + ([f"reasoning {v['reasoning_content']!r}"] if (v["reasoning_content"] or "").strip() else [])
    return bad + ([f"finish_reason {v['finish_reason']!r}"] if v["finish_reason"] != "stop" else []) + v["faults"]


class Desk:
    """The actor behind a server: scripts for the raw and the chat endpoint, and what is judged of their replies."""

    def __init__(self, run, srv):
        self.run, self.srv, self.fam, self.actor = run, srv, run.fam, Actor(run.fam, run.manifest)
        self.script = Script(self.fam, self.actor)

    def scripted(self, raw, **body) -> tuple[dict, list[int]]:
        """The request that makes the model write `raw`, and the tokens it will write. How many tokens follow the message
        is counted in the server's own rendering of a marked message; if that were wrong, the script would come out cut or late."""
        body = {"messages": [{"role": "user", "content": ""}], **body}
        key, mark = self.actor.shape_key(body), self.actor.sep_ch + self.actor.fill_ch * 8
        if key not in self.actor._tail:
            marked = copy.deepcopy({k: v for k, v in body.items() if k in ("messages", "tools", "chat_template_kwargs")})
            marked["messages"][-1]["content"] = mark
            self.actor._tail[key] = len(self.fam.encode(self.srv.post("/apply-template", marked)["prompt"].rsplit(mark, 1)[1]))
        req, out = self.actor.request(None, body, raw)
        return {**req, "temperature": 0.0}, out

    def both(self, path, body):
        return self.srv.post(path, body), self.srv.post_stream(path, body)

    def raw_reply(self, ids, stops, limit) -> tuple[dict, dict, list, dict]:
        """The reply to a script given as token ids, whole and streamed."""
        body = {**NEUTRAL, "prompt": self.script.prompt(ids), "n_predict": limit, "temperature": 0.0, "return_tokens": True, "cache_prompt": False,
                **({"stop": stops} if stops else {})}
        plain, events = self.both("/completion", body)
        joined = {"content": "".join(e.get("content", "") for e in events), "tokens": [t for e in events for t in e.get("tokens", [])]}
        return plain, joined, events, body

    def cut_faults(self, ids, stops, limit) -> dict:
        """What is wrong, by aspect, in the replies of /completion and /v1/completions to one script."""
        want = cut_reply(self.script, ids, stops, limit)
        made, bad = ids[:want["tokens"]], {"text": [], "end": [], "ids": [], "openai": []}
        plain, joined, events, body = self.raw_reply(ids, stops, limit)
        for how, r, last in (("whole", plain, plain), ("streamed", joined, events[-1])):
            if r["content"] != want["text"]:
                bad["text"].append(f"{how}: {r['content']!r}, not {want['text']!r}")
            end = (last.get("stop_type"), last.get("stopping_word") in want["words"], last.get("tokens_predicted"), last.get("tokens_evaluated"))
            if end != (want["end"], True, want["tokens"], self.actor.period):
                bad["end"].append(f"{how}: stop_type {end[0]!r}, stopping_word {last.get('stopping_word')!r}, {end[2]} tokens after {end[3]}")
            if r["tokens"] != made and (how == "whole" or all(_is_text(self.script.bytes(t)) for t in made)):      # streamed ids: issue 31451
                bad["ids"].append(f"{how}: {r['tokens']}, not {made}")
        if [bool(e.get("stop")) for e in events] != [False] * (len(events) - 1) + [True]:
            bad["end"].append("an event before the last one has stop: true, or the last one has not")
        body = {**NEUTRAL, "prompt": body["prompt"], "max_tokens": limit, "temperature": 0, "cache_prompt": False, **({"stop": stops} if stops else {})}
        plain, events = self.both("/v1/completions", body)
        reason = "length" if want["end"] == "limit" else "stop"
        texts = plain["choices"][0]["text"], "".join(c["text"] for e in events for c in e["choices"])
        bad["openai"] += [f"{how}: {t!r}, not {want['text']!r}" for how, t in zip(("whole", "streamed"), texts) if t != want["text"]]
        ends = [plain["choices"][0]["finish_reason"]], [c["finish_reason"] for e in events for c in e["choices"] if c["finish_reason"]]
        bad["openai"] += [f"{how}: finish_reason {r}" for how, r in zip(("whole", "streamed"), ends) if r != [reason]]
        bad["openai"] += S.usage_faults(plain.get("usage"), self.actor.period, want["tokens"]) + ([] if events.done else ["the stream has no [DONE]"])
        return bad

    def cut_check(self, cid, title, text, stops, end=True):
        ids = self.fam.encode(text) + ([self.fam.eos] if end else [])
        silent = self.raw_reply(ids, [], len(ids))[0]["tokens"]
        bad = ["the model did not write the script"] if silent != ids else []
        found = self.cut_faults(ids, stops, len(ids))
        bad += [f"{'/v1/completions' if k == 'openai' else '/completion'}: {f}" for k in ("text", "end", "openai") for f in found[k]]
        self.run.judge(cid, title, bad, expected=cut_reply(self.script, ids, stops, len(ids))["text"], observed=bad or "all right",
                       request={"script": text, "tokens": ids, "stop": stops, "n_predict": len(ids)})

    def message(self, req, how) -> dict:
        if how == "plain":
            return message_view(self.srv.chat(req)["choices"][0])
        s = assemble_stream(self.srv.chat_stream(req))
        return {**s["choices"].get(0, {"content": None, "reasoning_content": None, "tool_calls": [], "finish_reason": None}), "faults": s["faults"]}

    def number(self, cid, title, written):
        """A number that is valid JSON and valid for the schema's `type: number` reaches the client with its value."""
        turn = {"role": "assistant", "content": "", "tool_calls": [{"id": "functions.set_rate:0", "type": "function", "function": {"name": "set_rate", "arguments": {"rate": 12345}}}]}
        raw = turn_text(self.fam, turn, [C.RATE], enable_thinking=False).replace("12345", written)
        if written not in raw:
            self.run.record(cid, title, S.INFO, note="not applicable: the template does not write this call after its own generation prompt")
            return
        req, _ = self.scripted(raw, tools=[C.RATE], chat_template_kwargs={"enable_thinking": False})
        bad, seen = [], {}
        for how in ("plain", "stream"):
            v = self.message(req, how)
            seen[how] = [(c["name"], c["arguments"]) for c in v["tool_calls"]]
            try:
                (name, arguments), = seen[how]
                ok = name == "set_rate" and json.loads(arguments) == {"rate": float(written)}
            except ValueError:
                ok = False
            bad += [] if ok else [f"{how}: {seen[how]}"]
        self.run.judge(cid, title, bad, expected={"rate": float(written)}, observed=seen, request=req)

    def record_faults(self, top) -> tuple[list[str], dict, list[int], dict]:
        """(what is wrong with the probability records of a reply, its choice, the tokens written, the request). `logprobs` asks for the record of each token, `top_logprobs` for how many alternatives a record lists."""
        turn = turn_text(self.fam, C._a("Hello there."), enable_thinking=False)
        req, out = self.scripted(turn, chat_template_kwargs={"enable_thinking": False})
        req |= {"logprobs": True, "top_logprobs": top}
        r = self.srv.chat(req)["choices"][0]
        records = message_view(r)["records"]
        bad = [] if len(records) == len(out) else [f"{len(records)} records for {len(out)} tokens"]
        bad += [f"record {i} lists {len(x['top_logprobs'])} alternatives" for i, x in enumerate(records) if len(x["top_logprobs"]) != top][:1]
        if any(not abs(x["logprob"]) < 1e-6 for x in records):      # the scripted token leads by 40 logits
            bad.append("a record's own log-probability is not 0")
        streamed = self.message(req, "stream").get("records", [])         # before the text's there may be some of the format's own tokens
        if not "".join(x["token"] for x in streamed).endswith("Hello there."):
            bad.append(f"streamed: {len(streamed)} records, and the text's tokens are not among them")
        return bad, r, out, req


def actor_more(run):
    if not run.profile.native:
        return
    with run.server("actor", slots=SLOTS, ctx=4096, tag="-more") as srv:
        desk = Desk(run, srv)
        fam, actor, script = desk.fam, desk.actor, desk.script

        def cuts():
            def one(case):
                name, text, stops, limit = case
                ids = fam.encode(text) + [fam.eos]
                return name, desk.cut_faults(ids, stops, limit or len(ids))
            found = at_once(one, C.CUTS)
            for aspect, title in (("text", "/completion: the text ends just before the first stop string, whole and streamed"),
                                  ("end", "/completion says why a reply ended, at which stop string and after how many tokens"),
                                  ("ids", "/completion returns the ids of the generated tokens"),
                                  ("openai", "/v1/completions: text, finish_reason and usage of cut replies")):
                bad = [f"{name}: {f}" for name, b in found for f in b[aspect]]
                run.judge(f"actor.cuts.{aspect}", f"{title} ({len(C.CUTS)} replies)", bad[:3] + ([f"and {len(bad) - 3} more"] if len(bad) > 3 else []),
                          expected="as the script's own bytes say", observed=bad or "all right", request={"cases": [list(c) for c in C.CUTS]})

        def markers():
            """The markers of a reply's format belong to the format, not to the message."""
            raw = C.MARKERS.get(fam.name)
            titles = {"markers-only": "a streamed reply of the format's markers alone has no content",
                      "markers-and-text": "a reply's content is the text between the format's markers, whole and streamed"}
            if raw is None:
                for name, title in titles.items():
                    run.record(f"actor.{name}", title, S.INFO, note="not applicable: this family's format has no markers around a plain message")
                return
            req, _ = desk.scripted(raw)
            v = desk.message(req, "stream")
            run.judge("actor.markers-only", titles["markers-only"], empty_faults(v), expected={"content": "", "finish_reason": "stop"}, observed=S._comparable(v), request=req)
            req, _ = desk.scripted(raw + "Hi.")
            views = [desk.message(req, how) for how in ("plain", "stream")]
            run.judge("actor.markers-and-text", titles["markers-and-text"], [f"content {v['content']!r}" for v in views if v["content"].strip() != "Hi."],
                      expected="Hi.", observed=[S._comparable(v) for v in views], request=req)

        def chat_ids(case) -> tuple:
            """The other checks of this case ask /completion whether the model wrote the script. With tools, the chat endpoint
            puts a grammar over the reply, which can refuse a token; so the ids are read there too."""
            cid, title = f"actor.{case['id']}.chat-ids", "the chat endpoint generated exactly the scripted tokens"
            if case.get("tools") and "\nFalse\n" in case["reply"]:
                return cid, title, None, "not applicable: the template writes a boolean as Python does, False, which the tool's JSON Schema does not allow"
            req, out = desk.scripted(case["reply"], messages=case["messages"], **({"tools": case["tools"]} if case.get("tools") else {}), **case.get("params", {}))
            req |= {"logprobs": True, "top_logprobs": 1}
            got = [t for t in message_view(srv.chat(req)["choices"][0])["token_ids"] if t != fam.eos]
            want = [t for t in out if t != fam.eos][:case.get("made")]
            rest = iter(want)
            gaps, partial = len(want) - len(got), sum(not _is_text(script.bytes(t)) for t in want)
            ok = all(t in rest for t in got) and 0 <= gaps <= partial           # records inside a character are lost: issue 31451
            return cid, title, [] if ok else [f"the reply was {fam.decode(got)!r}"], {"expected": want, "observed": got, "request": req}

        run.attempt("actor.cuts", "stop strings and limits", cuts)
        for cid, t, text, stop, end in (("actor.stop.list", "a stop string of a line break, a dash and a space stops the reply before the list", "List:\n- x llama", "\n- ", True),
                                        ("actor.stop.absent", "a reply without its stop string is whole at the token limit", "one two three STOP", "XYZ", False)):
            run.attempt(cid, t, lambda a=(cid, t, text, [stop], end): desk.cut_check(*a))
        run.attempt("actor.markers", "markers of the format", markers)
        t = "logprobs with top_logprobs 1: a record per token, each with one alternative"

        def records():
            bad, r, out, req = desk.record_faults(1)
            run.judge("actor.logprobs.top-1", t, bad, expected=f"{len(out)} records", observed=r.get("logprobs"), request=req)
        run.attempt("actor.logprobs.top-1", t, records)
        t2 = "a number argument in scientific notation keeps its value"
        run.attempt("actor.number-argument", t2, lambda: desk.number("actor.number-argument", t2, "1e-7"))
        todo = [c for c in cases_for(fam) if "stop" not in c.get("params", {})]
        with cf.ThreadPoolExecutor(SLOTS) as ex:                     # asked four at a time, recorded in order
            asked = [ex.submit(chat_ids, c) for c in todo]
            for case, reply in zip(todo, asked):
                def told(reply=reply):
                    cid, title, bad, shown = reply.result()
                    if bad is None:
                        run.record(cid, title, S.INFO, note=shown)
                    else:
                        run.judge(cid, title, bad, **shown)
                run.attempt(f"actor.{case['id']}.chat-ids", "token ids of the chat endpoint", told)

    run.attempt("actor.cache-counts", "tokens from the cache", lambda: cache_counts(run))      # after the block: it has an engine of its own


def cache_counts(run):
    """`cache_n` is how many of a prompt's tokens were taken from what the slot holds: their common beginning, less one token
    when that is the whole prompt, because one has to be evaluated. `prompt_n` is the rest.

    What a slot holds is its last prompt and the reply to it only while the server has no prompt cache in memory. With one
    (--cache-ram, on by default) it may first put an earlier state into the slot, also under `id_slot`, and `cache_n` then
    depends on everything the process was asked before. So this check has an engine of its own, without that cache."""
    cid, title = "actor.cache-counts", "cache_n is the common beginning with what the slot holds, prompt_n is the rest"
    if run.url:
        run.record(cid, title, S.INFO, note="not run: it needs a server started with --cache-ram 0, and this one was started by someone else")
        return
    fam, actor = run.fam, Actor(run.fam, run.manifest)
    digits = [fam.encode(ch)[0] for ch in C.DIGITS]
    first = [digits[i * i % 10] for i in range(300)]
    other = [digits[(i * i + 1) % 10] for i in range(300)]
    bad, seen, held = [], {}, []
    with run.server("actor", slots=1, ctx=4096, args=("--cache-ram", "0"), tag="-cache-counts") as srv:
        for name, prompt in (("new", first), ("identical", first), ("longer", first + other[:40]), ("a beginning of it", first[:280]),
                             ("another end", first[:270] + other[270:]), ("nothing in common", other)):
            same = next((i for i, (a, b) in enumerate(zip(held, prompt)) if a != b), min(len(held), len(prompt)))
            r = srv.completion(prompt, n_predict=8, temperature=0.0, return_tokens=True, cache_prompt=True, id_slot=0)
            got, want = (r["timings"]["cache_n"], r["timings"]["prompt_n"]), min(same, len(prompt) - 1)
            seen[name] = got
            if got != (want, len(prompt) - want):
                bad.append(f"{name}: {got[0]} from the cache and {got[1]} evaluated, not {want} and {len(prompt) - want}")
            reply = I.mirror_expect(prompt, 8, actor.period, actor.cycle)
            if r["tokens"] != reply:
                bad.append(f"{name}: the reply is wrong")
            held = prompt + reply[:-1]                      # the last token of a reply is not evaluated
    run.judge(cid, title, bad, expected="six prompts in a row", observed=seen, request={"prompts": "see cache_counts in serverchecks.py"})


# ---- schema: what a grammar or a JSON Schema lets through ---------------------------------------------------------

def one_text(run, srv, cid, title, schema, text):
    """A schema that one text alone satisfies. The reply is JSON, so what JSON must escape is escaped."""
    body = srv.completion_body("x", n_predict=16, temperature=0.0, json_schema=schema)
    r = srv.post("/completion", body)
    try:
        value, bad = json.loads(r["content"]), []
        if value != text:
            bad = [f"the reply {r['content']} is JSON for {value!r}, not for {text!r}"]
    except ValueError:
        bad = [f"the reply {r['content']} is not JSON"]
    if r.get("stop_type") != "eos":
        bad.append(f"stop_type is {r.get('stop_type')}")
    run.judge(cid, title, bad, expected=json.dumps(text), observed=r["content"], request=body)


def written_number(run, srv, script, cid, title, written):
    """The model writes a number that JSON allows, under a schema that allows every number."""
    ids = run.fam.encode(written) + [run.fam.eos]
    body = srv.completion_body(script.prompt(ids), n_predict=len(ids), temperature=0.0, return_tokens=True)
    free = srv.post("/completion", body)["content"]
    body = {**body, "json_schema": {"type": "number"}}
    got = srv.post("/completion", body)["content"]
    bad = ["the model did not write the script without the schema"] if free != written else []
    run.judge(cid, title, bad + ([] if got == written else [f"the reply is {got}"]), expected=written, observed=got, request=body)


def schema_checks(run):
    fam, F = run.fam, S.Faces(run)
    weight = dict(zip(F.text, F.base.faces))

    def one(ch) -> int:
        ids = [fam.eos] if ch == "<end>" else fam.encode(ch)
        if len(ids) != 1:
            raise ValueError(f"{ch!r} is not one token here")
        return ids[0]

    with run.server("dice", slots=SLOTS, ctx=1024, tag="-schema") as srv:

        def constrained(name, field, value, written, raised):
            """At each step the tokens the constraint allows keep the ratios of their weights, and the end of the text is one of
            them exactly where the text may end. A forbidden token is raised above all others, so that the engine's first draw,
            which it makes without the constraint, never fits; the record then states the law under the constraint."""
            g = Grammar(written or value)
            w = {**weight, **{ch: F.base.floor_each * math.exp(b) for ch, b in raised.items()}}
            bias = [[one(ch), b] for ch, b in {**raised, "Z": 100}.items()]
            bad, worst, steps, body = [], 0.0, 0, None
            for seed in (1, 2, 3):
                body = srv.completion_body("x", n_predict=8, seed=seed, n_probs=14, post_sampling_probs=True, logit_bias=bias, **{field: value})
                r = srv.post("/completion", body)
                state = g.start()
                for record in r["completion_probabilities"]:
                    law = {ch: p for ch, p in w.items() if (None in state if ch == "<end>" else g.step(state, ch))}
                    total = sum(law.values())
                    got = {"<end>" if t["id"] == fam.eos else t["token"]: t["prob"] for t in record["top_probs"]}
                    off = {ch: (got.get(ch, 0.0), law.get(ch, 0.0) / total) for ch in {*law, *got}}
                    worst, steps = max(worst, *(abs(a - b) for a, b in off.values())), steps + 1
                    bad += [f"{r['content']!r}, step {steps}: {ch!r} has {a:.4f}, the law says {b:.4f}" for ch, (a, b) in off.items() if abs(a - b) > CONSTRAINED_TOL]
                    if record["id"] == fam.eos:
                        break
                    state = g.step(state, record["token"])
                    if not state:
                        bad.append(f"{r['content']!r} is not allowed")
                        break
            run.judge(f"schema.stated.{name}", f"the stated law under a constraint ({name}), at every step of three replies", bad[:3], note=f"{steps} steps, largest difference {worst:.1e}",
                      expected="the designed law, cut to what the constraint allows", observed=bad or "as designed", request=body)

        def multi_digit():
            """A token of several digits is on offer exactly where all of its digits fit."""
            cid, title = "schema.tokens-of-several-digits", "tokens of several digits are offered only where all of their digits fit"
            if any(len(fam.encode(t)) != 1 for t in C.MULTI_DIGIT):
                run.record(cid, title, S.INFO, note="not applicable: this tokenizer writes each digit as its own token")
                return
            bias = [[one(t), 39] for t in C.MULTI_DIGIT] + [[fam.eos, 39], [one("Z"), 100]]
            bad, steps, body = [], 0, None
            for bounds, written in (({"minimum": 0, "maximum": 255}, 'root ::= "0" | [1-9] [0-9]? | "1" [0-9] [0-9] | "2" [0-4] [0-9] | "25" [0-5]'),
                                    ({"minimum": 10, "maximum": 99}, "root ::= [1-9] [0-9]")):
                g = Grammar(written)
                for seed in (1, 2, 3):
                    body = srv.completion_body("x", n_predict=4, seed=seed, n_probs=24, post_sampling_probs=True, logit_bias=bias, json_schema={"type": "integer", **bounds})
                    state = g.start()
                    for record in srv.post("/completion", body)["completion_probabilities"]:
                        want = {t for t in (*C.MULTI_DIGIT, *C.DIGITS) if g.step(state, t)} | ({"<end>"} if None in state else set())
                        got = {"<end>" if t["id"] == fam.eos else t["token"] for t in record["top_probs"] if t["prob"] > 1e-9}
                        steps += 1
                        if want != got:
                            bad.append(f"{bounds}: missing {sorted(want - got)}, wrongly offered {sorted(got - want)}")
                        if record["id"] == fam.eos:
                            break
                        state = g.step(state, record["token"])
            run.judge(cid, title, bad[:3], note=f"{steps} steps", expected="every token that fits, and no other", observed=bad or "as expected", request=body)

        def integer_bounds():
            """The grammar the server makes from two bounds, read back and matched here against every whole number near them."""
            bounds, bad = list(dict.fromkeys(C.INTEGER_BOUNDS)), []
            numbers = [str(n) for n in range(-2100, 2101)]

            def grammar(b):
                return srv.completion("x", n_predict=0, json_schema={"type": "integer", "minimum": b[0], "maximum": b[1]})["generation_settings"].get("grammar")
            for (low, high), text in zip(bounds, at_once(grammar, bounds)):
                if not text:
                    run.record("schema.integer-bounds", "integer bounds", S.INFO, note="this build does not return the grammar it made")
                    return
                got = Grammar(text).language("-0123456789", len(str(max(abs(low), abs(high)))) + 2) - {"-0"}       # minus zero is JSON for 0
                want = {n for n in numbers if low <= int(n) <= high}
                if got != want:
                    bad.append(f"{low} to {high}: lets through {sorted(got - want)[:4]}, refuses {sorted(want - got)[:4]}")
            run.judge("schema.integer-bounds", f"a minimum and a maximum let exactly the whole numbers between them through ({len(bounds)} pairs)", bad[:3],
                      expected="the numbers from the minimum to the maximum", observed=bad or "exact", request={"json_schema": {"type": "integer", "minimum": bounds[0][0], "maximum": bounds[0][1]}})

        def response_formats():
            """Four ways to send one schema."""
            cid, title = "schema.request-forms", "a schema is followed in each of the four forms a chat request can send it in"
            if fam.strict_replies:
                run.record(cid, title, S.INFO, note="not applicable: this family's reply format puts markers around the JSON, which the dice does not write")
                return
            if fam.name in C.SCHEMA_AFTER_REASONING:
                run.record(cid, title, S.INFO, note="not applicable: the schema holds from the end of the reasoning on, which the dice never writes")
                return
            schema = {"type": "object", "properties": {"a": {"type": "integer", "minimum": 1, "maximum": 3}}, "required": ["a"], "additionalProperties": False}
            forms = {"json_object": {"response_format": {"type": "json_object", "schema": schema}}, "json_schema": {"response_format": {"type": "json_schema", "schema": schema}},
                     "OpenAI's json_schema": {"response_format": {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": schema}}}, "the field json_schema": {"json_schema": schema}}
            bad, seen, body = [], {}, None
            for name, form in forms.items():
                body = {"messages": S.GO, "max_tokens": 60, "temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}, **form}
                seen[name] = message_view(srv.chat(body)["choices"][0])["content"]
                try:
                    value = json.loads(seen[name])
                    ok = set(value) == {"a"} and type(value["a"]) is int and 1 <= value["a"] <= 3
                except (ValueError, TypeError):
                    ok = False
                bad += [] if ok else [f"{name}: {seen[name]!r}"]
            run.judge(cid, title, bad, expected='{"a": 1}, {"a": 2} or {"a": 3}', observed=seen, request=body)

        for case in C.CONSTRAINED:
            run.attempt(f"schema.stated.{case[0]}", "a law under a constraint", lambda c=case: constrained(*c))
        run.attempt("schema.tokens-of-several-digits", "tokens of several digits", multi_digit)
        run.attempt("schema.integer-bounds", "integer bounds", integer_bounds)
        for name, (what, text) in C.ESCAPED.items():
            t = f"{what} in a string's `const` is written as JSON"
            run.attempt(f"schema.const.{name}", t, lambda a=(f"schema.const.{name}", t, {"type": "string", "const": text}, text): one_text(run, srv, *a))
        run.attempt("schema.request-forms", "response_format", response_formats)

    script = Script(fam, Actor(fam, run.manifest))
    with run.server("actor", slots=1, ctx=2048, tag="-schema") as srv:

        t = 'the schema {"type": "number"} lets the model write a number in scientific notation'
        run.attempt("schema.number", t, lambda: written_number(run, srv, script, "schema.number", t, "1e-7"))
