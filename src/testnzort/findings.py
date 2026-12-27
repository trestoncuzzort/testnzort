"""Checks that fail on llama.cpp b13642: twenty-three faults found by a search through its server.

Each is the plain request of a check in `serverchecks.py` or `apichecks.py` with one thing changed, and that check is its
control. The expected values come from the written definition named in the check, from the construction of the instruments or
from the publisher's tokenizer and template. docs/findings.md has a paragraph on each, `known/` the text each failure shows.

A check whose id holds `readme` compares the server with its README, tools/server/README.md. A failure there is a fault in
the text, not in what the server does.
"""
from __future__ import annotations

import numpy as np

from . import apichecks as A
from . import samplerlaws as R
from . import servercases as C
from . import serverchecks as V
from . import suite as S
from .actor import Actor
from .chat import render
from .llamacpp import message_view

SPLIT = "🦙🥑🧿𝒳"                # characters that these tokenizers write with several tokens
PATTERNS = {"quote": '^1"2$', "backslash": "^1\\\\n$"}      # each allows the text of servercases.ESCAPED and no other


# ---- mirostat (arXiv 2007.14966). Definition 1: S(X) = -log2 P(X) under the model's own distribution, that is, before the cut.
# Both versions start with mu = 2 tau, cut, draw a token X and set mu = mu - eta (S(X) - tau).

def surprise(x, token: int) -> float:
    return float(-np.log2(R.softmax(x)[token]))


def mirostat_mu(mu: float, observed: float, tau: float, eta: float) -> float:
    return mu - eta * (observed - tau)


def dice(run):
    with run.server("dice", slots=1, ctx=4096, tag="-findings") as srv:
        d = V.Dice(run, srv)
        D, name = d.D, d.name

        def second_step(version, tau, cut):
            """The first token moves the cut. By how much depends on its surprise under the model, before the cut."""
            bad, told, explained, seen, body, eta = [], 0, 0, [], None, 1.0
            for seed in range(1, 9):
                records, tokens, body = d.ask(n=2, seed=seed, mirostat=version, mirostat_tau=tau, mirostat_eta=eta)
                first = cut(D, 2 * tau)
                before, after = surprise(D, tokens[0]), surprise(first, tokens[0])
                right, wrong = (cut(D, mirostat_mu(2 * tau, s, tau, eta)) for s in (before, after))
                told += not np.array_equal(right, wrong)
                f = d.faults(records[1], right)
                if f:
                    explained += not d.faults(records[1], wrong)
                    bad.append(f"after {name.get(tokens[0])!r} (surprise {before:.3f}, after the cut {after:.3f}): {f[0]}")
                seen.append({"seed": seed, "first": name.get(tokens[0]), "second step": d.shown({t["id"]: t["prob"] for t in records[1]["top_probs"]}), "expected": d.shown(d.law_of(right))})
            cause = "all explained by the surprise after the cut" if explained == len(bad) else f"{explained} of them explained by the surprise after the cut"
            bad = [f"{len(bad)} of 8 second steps are wrong, {cause}: {bad[0]}"] if bad else []
            if not told:
                bad.append("no first token told the two rules apart, so nothing was tested")
            run.judge(f"dice.mirostat-{version}.second-step", f"mirostat {version} moves its cut by the surprise the model gives the token, not by the surprise after the cut", bad,
                      expected="8 second steps by the paper's rule", observed=seen, request=body)

        def redraw(cid, title, grammar, allowed, must_redraw):
            """The first step's cut is at 2 tau. A token that the grammar refuses is not part of the text and moves nothing."""
            tau, eta, bad, kinds, explained, body = 1.7, 2.0, [], [], 0, None
            G = R.keep(D, [d.F.ids[i] for i in allowed])
            laws = {"drawn at once": R.mirostat2_cut(D, 2 * tau), "drawn again under the grammar": R.mirostat2_cut(G, 2 * tau)}
            refused = surprise(laws["drawn at once"], d.F.ids[0])
            moved = R.mirostat2_cut(G, mirostat_mu(2 * tau, refused, tau, eta)) if must_redraw else None      # the fault, for its name
            for seed in range(1, 13):
                records, tokens, body = d.ask(seed=seed, mirostat=2, mirostat_tau=tau, mirostat_eta=eta, grammar=grammar)
                kind = next((k for k, x in laws.items() if not d.faults(records[0], x)), None)
                if kind is None:
                    kept = {t["id"] for t in records[0]["top_probs"] if t["prob"] > 0}
                    kind = f"another cut, which keeps {''.join(sorted(name.get(t, '?') for t in kept))}"
                    explained += moved is not None and not d.faults(records[0], moved)
                    bad.append(f"seed {seed}: {kind}")
                kinds.append(kind)
            if must_redraw and set(kinds) == {"drawn at once"}:
                bad.append("the grammar refused no draw, so nothing was tested")
            counted = {k: kinds.count(k) for k in dict.fromkeys(kinds)}
            if explained:
                bad = [f"{len(bad)} of 12 first cuts are wrong, {'all' if explained == len(bad) else explained} where a refused draw of '0' moves the cut: {bad[0]}"]
            run.judge(cid, title, bad[:2], expected=list(laws), observed=counted, request=body)

        run.attempt("dice.mirostat-1.second-step", "mirostat 1", lambda: second_step(1, 2.2, R.mirostat1_cut))
        run.attempt("dice.mirostat-2.second-step", "mirostat 2", lambda: second_step(2, 1.7, R.mirostat2_cut))
        run.attempt("dice.mirostat-2.grammar", "mirostat 2 with a grammar", lambda: redraw(
            "dice.mirostat-2.grammar", "a draw that the grammar refuses does not move mirostat's cut", "root ::= [1-9]+", range(1, 10), True))
        run.attempt("dice.mirostat-2.wide-grammar", "mirostat 2 with a grammar", lambda: redraw(
            "dice.mirostat-2.wide-grammar", "a grammar that refuses nothing leaves mirostat's cut alone", "root ::= [0-9]+", range(10), False))


# ---- prompts ------------------------------------------------------------------------------------------------------

def mirror(run):
    fam, bos = run.fam, V.bos_text(run.fam)
    with run.server("actor", slots=2, ctx=4096, tag="-findings-prompts") as srv:

        def tool_result():
            """OpenAI's API lets a tool result be a string or a list of text parts. How a template prints the parts is its own
            affair; that the text is there is not."""
            body = {"messages": C.TIME_CALL + [{"role": "tool", "tool_call_id": "functions.get_time:0", "content": [{"type": "text", "text": "12:30"}]}]}
            got = V.rendered(srv, body)
            run.judge("mirror.tool-result.parts", "a tool result sent as a list of text parts is in the prompt", [] if "12:30" in got else ["the result 12:30 is not in the prompt"],
                      expected="a prompt that holds 12:30", observed=got, request=body)

        def no_thinking():
            """With thinking off, a template may close the reasoning with a bare tag. The start of the reply comes after that."""
            cid, title = "mirror.prefill.no-thinking", "with thinking off, a prefilled answer follows the template's own closing tag"
            body = {"messages": [C._U, C._a(C.PREFILL)], "chat_template_kwargs": {"enable_thinking": False}}
            off = {**V.DEFAULTS, "enable_thinking": False}
            opened = render(fam, [C._U], **off)
            tail = opened[len(render(fam, [C._U], add_generation_prompt=False, **off)):]
            if "</think>" not in tail or "<think>" in tail:
                run.record(cid, title, S.INFO, note="not applicable: this family's template does not end its prompt with a bare </think>")
                return
            got = V.rendered(srv, body)
            want = (opened + C.PREFILL).removeprefix(bos)
            run.judge(cid, title, [] if got.removeprefix(bos) == want else [f"the prompt ends in {got[-(len(C.PREFILL) + 30):]!r}"], expected=want, observed=got, request=body)

        run.attempt("mirror.tool-result.parts", "a tool result as text parts", tool_result)
        t = "a last assistant message that is empty opens the assistant's turn"
        run.attempt("mirror.prefill.empty", t, lambda: V.prefilled(run, srv, "mirror.prefill.empty", t, ""))
        run.attempt("mirror.prefill.no-thinking", "prefill without thinking", no_thinking)
        for name, what, schema, words in (("enum-null", "an enum that holds null", {"type": "string", "nullable": True, "enum": ["low", "high", None]}, ["level", "low", "high"]),
                                          ("true", "the schema `true`, which means the same as {}", True, ["level"])):
            t2 = f"a tool parameter with {what} is accepted and reaches the prompt"
            run.attempt(f"mirror.tool-schema.{name}", t2, lambda a=(f"mirror.tool-schema.{name}", t2, schema, words): V.tool_schema(run, srv, *a))
        t3 = "the text '<s>old</s> new' reaches the model as the publisher's tokenizer splits it"
        run.attempt("mirror.text.closing-s-tag", t3, lambda: V.text_received(run, srv, "mirror.text.closing-s-tag", t3, "<s>old</s> new"))


# ---- replies ------------------------------------------------------------------------------------------------------

def split_character(script: V.Script) -> str | None:
    """A character whose first token also holds the space before it, and is not text by itself."""
    for ch in SPLIT:
        for t in script.fam.encode("go " + ch):
            b = script.bytes(t)
            if b.startswith(b" ") and len(b) > 1 and b" " + ch.encode() != b and not V._is_text(b):
                return ch
    return None


def actor(run):
    with run.server("actor", slots=V.SLOTS, ctx=4096, tag="-findings") as srv:
        desk = V.Desk(run, srv)

        def split():
            cid, ch = "actor.stop.split-character", split_character(desk.script)
            title = "a stop string whose last space shares a token with the next character's first bytes still stops the reply"
            if ch is None:
                run.record(cid, title, S.INFO, note="not applicable: this tokenizer writes each of the characters tried without such a token")
                return
            desk.cut_check(cid, title, f"List:\n- {ch} llama", ["\n- "])
            desk.cut_check("actor.stop.whole-character", "the same reply with a word before that character is stopped", f"List:\n- x {ch} llama", ["\n- "])

        def empty_message():
            """A complete reply with nothing in it. The markers belong to the format, not to the message."""
            cid, title, raw = "actor.empty-message.plain", "a whole reply that holds only the format's markers has no content", C.MARKERS.get(run.fam.name)
            if raw is None:
                run.record(cid, title, S.INFO, note="not applicable: this family's format has no markers around an empty message")
                return
            req, _ = desk.scripted(raw)
            v = desk.message(req, "plain")
            run.judge(cid, title, V.empty_faults({"faults": [], **v}), expected={"content": "", "finish_reason": "stop"}, observed=S._comparable(v), request=req)

        def no_alternatives():
            """OpenAI's API allows 0 to 20 for `top_logprobs`; `logprobs` alone decides whether there are records."""
            bad, r, out, req = desk.record_faults(0)
            if "logprobs" not in r:
                bad = [f"0 records for {len(out)} tokens, logprobs is missing", *bad[1:]]
            run.judge("actor.logprobs.top-0", "logprobs with top_logprobs 0: a record per token, each without alternatives", bad, expected=f"{len(out)} records", observed=r.get("logprobs"), request=req)

        def readme_tokens_cached():
            """The README: `tokens_cached` is the number of tokens from the prompt which could be re-used from the previous completion."""
            prompt = [run.fam.encode(C.DIGITS[i * i % 10])[0] for i in range(40)]
            r = srv.completion(prompt, n_predict=8, temperature=0.0)
            got, reused = r.get("tokens_cached"), r["timings"]["cache_n"]
            run.judge("actor.readme.tokens-cached", "tokens_cached is what the README says, the prompt's tokens that were re-used",
                      [] if got == 0 else [f"tokens_cached is {got} where nothing was re-used (cache_n {reused})" + (", the slot's own count: 40 of the prompt and 7 of the reply" if got == 47 else "")],
                      expected=0, observed={"tokens_cached": got, "cache_n": reused}, request={"prompt": prompt, "n_predict": 8, "cache_prompt": False})

        run.attempt("actor.stop.split-character", "a stop string before a character of several tokens", split)
        t = "text held back for a stop string that does not come is sent when the token limit ends the stream"
        run.attempt("actor.limit.held-text", t, lambda: desk.cut_check("actor.limit.held-text", t, "one two three STOP", ["STOPPED"], end=False))
        run.attempt("actor.empty-message.plain", "an empty message", empty_message)
        run.attempt("actor.logprobs.top-0", "probability records without alternatives", no_alternatives)
        t2 = "a number argument the model writes as 1e-07 keeps its value"
        run.attempt("actor.number.exponent-07", t2, lambda: desk.number("actor.number.exponent-07", t2, "1e-07"))
        run.attempt("actor.readme.tokens-cached", "tokens_cached", readme_tokens_cached)


# ---- a context shift ----------------------------------------------------------------------------------------------

def state(run):
    """The README: `n_keep` is the number of tokens from the prompt to retain. llama-completion limits it to the prompt."""
    cid, title, n = "state.n-keep.more", "a context shift with n_keep 100 keeps 10 tokens of a prompt of 10", 100
    with run.server("dice", slots=1, ctx=A.SHIFT_CTX, args=("--context-shift", "--cache-ram", "0"), tag="-findings") as srv:

        def more():
            start = A.shift_prompt(run)[1]
            found, whole = A.slot_after_shift(run, srv, n, len(start))
            bad = [] if found == whole else [f"the slot does not hold the first {len(start)} tokens and the later half of the rest"]
            if bad and len(set(A.slot_after_shift(run, srv, n, n))) == 1:
                bad = [f"the first {n} tokens were kept, {n - len(start)} of them from the reply"]
            run.judge(cid, title, bad, expected=f"the {len(start)} tokens of the prompt stay", observed=f"{found} of {whole} tokens as expected",
                      request={"prompt": start, "n_predict": A.SHIFT_CTX, "n_keep": n})
        run.attempt(cid, title, more)


# ---- schemas ------------------------------------------------------------------------------------------------------

def schema(run):
    with run.server("dice", slots=1, ctx=1024, tag="-findings-schema") as srv:
        for name, (what, text) in C.ESCAPED.items():
            t = f"{what} in a string's `pattern` is written as JSON"
            run.attempt(f"schema.pattern.{name}", t, lambda a=(f"schema.pattern.{name}", t, {"type": "string", "pattern": PATTERNS[name]}, text): V.one_text(run, srv, *a))
    with run.server("actor", slots=1, ctx=2048, tag="-findings-schema") as srv:
        script = V.Script(run.fam, Actor(run.fam, run.manifest))
        t2 = 'the schema {"type": "number"} lets the model write 1e-07'
        run.attempt("schema.number.exponent-07", t2, lambda: V.written_number(run, srv, script, "schema.number.exponent-07", t2, "1e-07"))


# ---- /v1/messages, /v1/responses and prefilled answers --------------------------------------------------------------

def api(run):
    fam = run.fam
    with run.server("actor", slots=2, ctx=4096, tag="-findings-api") as srv:
        act = Actor(fam, run.manifest)

        def document():
            """A refusal would do as well: the request must not be answered as if the document were not there."""
            cid, title = "api.messages.document", "/v1/messages: a document block reaches the prompt or is refused, not dropped without a word"
            asked = {"messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": A.SENTENCE}},
                                                               {"type": "text", "text": A.HI["content"]}]}]}
            try:
                srv.post(A.MESSAGES, asked)
            except S.HttpError as e:
                run.judge(cid, title, [], expected="the document, or a refusal", observed=f"HTTP {e.status}", request=asked)
                return
            A.counted(run, srv, cid, title, A.MESSAGES, asked, least=A.sentence_and(fam))

        def prefill():
            """`echo` decides whether the reply repeats the prefilled text; it is off by default."""
            chat = {"messages": A.script(srv, act, A.REST, prefill=A.START), "max_tokens": 40, "temperature": 0}
            A.said(run, "api.chat.prefill-whole", "chat: the whole reply to a prefilled answer is its continuation", message_view(srv.chat(chat)["choices"][0])["content"], A.REST, chat)
            A.said(run, "api.messages.prefill-whole", "/v1/messages: the whole reply to a prefilled answer is its continuation", A.texts(srv.post("/v1/messages", chat)["content"]), A.REST, chat)

        def call_id():
            """Kimi K2 writes a call's id itself, and its template prints the ids of earlier calls. Another id in the reply comes
            back in the next prompt, where the model reads an id that it never wrote."""
            cid, title = "api.responses.call-id", "/v1/responses: a tool call has the id that the model wrote"
            if fam.name != "kimi-k2":
                run.record(cid, title, S.INFO, note="not applicable: in this family's format the model writes no id")
                return
            body = {"input": A.script(srv, act, A.KIMI_CALL, tools=[A.TOOL])[0]["content"], "max_output_tokens": 200, "temperature": 0, "tools": [{"type": "function", **A.TOOL["function"]}]}
            got = [o.get("call_id") for o in srv.post("/v1/responses", body)["output"] if o["type"] == "function_call"]
            run.judge(cid, title, [] if got == [A.KIMI_ID] else [f"the id is {got}"], expected=[A.KIMI_ID], observed=got, request=body)

        run.attempt("api.messages.document", "document blocks", document)
        t = "/v1/responses: `instructions: null` is the same as leaving it out"
        run.attempt("api.responses.instructions-null", t, lambda: A.counted(run, srv, "api.responses.instructions-null", t, A.RESPONSES,
                                                                            {"input": A.HI["content"], "instructions": None}, want=A.tokens_of(fam, A.HI)))
        t2 = "/v1/responses: an earlier assistant message with a part of the type refusal is accepted"
        run.attempt("api.responses.refusal", t2, lambda: A.counted(run, srv, "api.responses.refusal", t2, A.RESPONSES,
                                                                   {"input": A.history({"type": "refusal", "refusal": "No."})}, least=len(fam.encode("Hi 12 Go on"))))
        run.attempt("api.prefill-whole", "a prefilled answer, not streamed", prefill)
        run.attempt("api.responses.call-id", "ids of tool calls", call_id)

    with run.server("dice", slots=2, ctx=1024, tag="-findings-api") as srv:

        def output_format():
            cid, title = "api.messages.schema", "/v1/messages follows the schema in `output_config.format`"
            if fam.strict_replies or fam.name in C.SCHEMA_AFTER_REASONING:
                run.record(cid, title, S.INFO, note="not applicable: this family's reply format puts something before the JSON, which the dice does not write")
                return
            body = {"messages": [A.HI], "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                    "output_config": {"format": {"type": "json_schema", "schema": A.SEVEN}}}
            A.said(run, cid, title, A.texts(srv.post("/v1/messages", body)["content"]), '"7"', body)

        def readme_defaults():
            """With one seed, a field that is left out and the same field written out with its default give the same reply."""
            cid, title = "api.messages.readme-defaults", "/v1/messages: temperature and top_p have the defaults that the README names"
            if fam.strict_replies:
                run.record(cid, title, S.INFO, note="not applicable: the server refuses this family's replies without its markers, which the dice does not write")
                return
            body = {"messages": [A.HI], "max_tokens": 200, "extra_params": {"seed": 1}}
            ask = lambda **k: srv.post("/v1/messages", {**body, **k})["content"]
            left_out, again, readme, used = ask(), ask(), ask(temperature=1.0, top_p=1.0), ask(temperature=0.8, top_p=0.95)
            if left_out != again:
                raise ValueError("the same seed gave two replies, so nothing can be compared")
            run.judge(cid, title, [] if left_out == readme else ["the README says 1.0 and 1.0; the server " + ("uses 0.8 and 0.95" if left_out == used else "uses other values")],
                      expected="the reply with temperature 1.0 and top_p 1.0 written out", observed={"left out": left_out, "1.0 and 1.0": readme, "0.8 and 0.95": used}, request=body)

        run.attempt("api.messages.schema", "a schema for the reply", output_format)
        run.attempt("api.messages.readme-defaults", "documented defaults", readme_defaults)


def more(group: str, run):
    """The checks of this module that belong to a group of suite.py."""
    if run.profile.native:
        {"dice": dice, "mirror": mirror, "actor": actor, "state": state, "schema": schema, "api": api}[group](run)
