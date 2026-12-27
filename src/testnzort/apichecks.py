"""Checks of llama.cpp's `/v1/messages` and `/v1/responses`, of a prefilled answer, and of what a context shift keeps.

`/v1/messages` follows Anthropic's Messages API and `/v1/responses` OpenAI's Responses API. The server turns both into a chat
request, so what is checked is the turning: that the request reaches the model, and that the reply says what the model wrote.
Expected prompts come from the family's own template, expected replies from the script given to the actor.
"""
from __future__ import annotations

from . import servercases as C
from . import serverchecks as V
from . import suite as S
from .actor import Actor
from .llamacpp import HttpError, assemble_stream, message_view

HI = {"role": "user", "content": "Hi 12"}
SENTENCE = "The code is 4711."
SEVEN = {"type": "string", "enum": ["7"]}
CITY = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather.", "parameters": CITY}}
KIMI_ID = "functions.get_weather:0"
KIMI_CALL = ('<|tool_calls_section_begin|><|tool_call_begin|>' + KIMI_ID + '<|tool_call_argument_begin|>{"city": "Paris"}'
             '<|tool_call_end|><|tool_calls_section_end|>')
START, REST = "The answer", " is 42."
MESSAGES, RESPONSES = "/v1/messages/count_tokens", "/v1/responses/input_tokens"


def texts(blocks) -> str:
    return "".join(b.get("text", "") for b in blocks)


def tokens_of(fam, *messages) -> int:
    return len(fam.encode(V.reference(fam, {"messages": list(messages)})))


def counted(run, srv, cid, title, path, request, want: int | None = None, least: int = 0):
    """The number of tokens the endpoint makes of a prompt, against the reference's; or, where no document says how the text
    should look in the prompt, at least so many. Asked of the endpoint's own counter, which needs no reply."""
    try:
        got = srv.post(path, request)["input_tokens"]
        bad = [f"{got} prompt tokens, not {want}"] if want is not None and got != want else []
        if want is None and got < least:
            bad = [f"{got} prompt tokens, fewer than {least}"]
    except HttpError as e:
        got = f"HTTP {e.status}: {e.body[:300]}"
        bad = [got]
    run.judge(cid, title, bad, expected=f"at least {least} prompt tokens" if want is None else f"{want} prompt tokens", observed=got, request=request)


def sentence_and(fam) -> int:
    """How many tokens a prompt has at least that holds the sentence beside the user's message."""
    return tokens_of(fam, HI) + len(fam.encode(SENTENCE)) - 1             # one less: a token may join the texts


def history(part) -> list[dict]:
    return [HI, {"type": "message", "id": "m", "status": "completed", "role": "assistant", "content": [part]}, {"role": "user", "content": "Go on"}]


def script(srv, actor, raw, prefill=None, tools=None) -> list[dict]:
    """The conversation that makes the actor write `raw`; what follows the script is counted in the server's own rendering."""
    mark = actor.sep_ch + actor.fill_ch * 8
    after = [{"role": "assistant", "content": prefill}] if prefill else []
    prompt = srv.post("/apply-template", {"messages": [{"role": "user", "content": mark}] + after, **({"tools": tools} if tools else {})})["prompt"]
    return [{"role": "user", "content": actor.message(raw, len(actor.fam.encode(prompt.rsplit(mark, 1)[1])))[0]}] + after


def said(run, cid, title, got, want, request):
    run.judge(cid, title, [] if got == want else [f"the reply is {got!r}"], expected=want, observed=got, request=request)


def api_checks(run):
    fam = run.fam

    # ---- prompts, counted, and replies, scripted
    with run.server("actor", slots=2, ctx=4096, tag="-api") as srv:
        actor = Actor(fam, run.manifest)

        def text_block():
            asked = [{"role": "user", "content": [{"type": "text", "text": SENTENCE + "\n"}, {"type": "text", "text": HI["content"]}]}]
            counted(run, srv, "api.messages.text-blocks", "/v1/messages: all text blocks of a message reach the prompt", MESSAGES, {"messages": asked}, least=sentence_and(fam))

        def instructions():
            brief = {"role": "system", "content": "Be brief."}
            for name, title, given, want in (("plain", "a request with nothing but `input` is a user message", {}, tokens_of(fam, HI)),
                                             ("instructions", "`instructions` is the system message", {"instructions": brief["content"]}, tokens_of(fam, brief, HI))):
                counted(run, srv, f"api.responses.{name}", f"/v1/responses: {title}", RESPONSES, {"input": HI["content"], **given}, want=want)

        def earlier_answer():
            counted(run, srv, "api.responses.history", "/v1/responses: an earlier answer is accepted as part of the input", RESPONSES,
                    {"input": history({"type": "output_text", "text": "No.", "annotations": []})}, least=len(fam.encode("Hi 12 Go on")))

        def prefill():
            """A last assistant message is continued. With `echo` the reply begins with it."""
            chat = {"messages": script(srv, actor, REST, prefill=START), "max_tokens": 40, "temperature": 0}
            said(run, "api.chat.prefill-stream", "chat: the streamed reply to a prefilled answer is its continuation",
                 assemble_stream(srv.chat_stream(chat))["choices"][0]["content"], REST, chat)
            said(run, "api.messages.prefill-stream", "/v1/messages: the streamed reply to a prefilled answer is its continuation",
                 "".join(e["delta"].get("text", "") for e in srv.post_stream("/v1/messages", chat) if e["type"] == "content_block_delta"), REST, chat)
            chat = {**chat, "echo": True}
            said(run, "api.chat.prefill-echo", "chat: with `echo` the reply begins with the prefilled text",
                 [message_view(srv.chat(chat)["choices"][0])["content"], assemble_stream(srv.chat_stream(chat))["choices"][0]["content"]], [START + REST] * 2, chat)

        def call_id():
            """Kimi K2 writes a call's id itself, and its template prints the ids of earlier calls."""
            cid, title = "api.messages.call-id", "/v1/messages: a tool call has the id that the model wrote"
            if fam.name != "kimi-k2":
                run.record(cid, title, S.INFO, note="not applicable: in this family's format the model writes no id")
                return
            body = {"messages": script(srv, actor, KIMI_CALL, tools=[TOOL]), "max_tokens": 200, "temperature": 0,
                    "tools": [{"name": "get_weather", "description": "Get the weather.", "input_schema": CITY}]}
            got = [b.get("id") for b in srv.post("/v1/messages", body)["content"] if b["type"] == "tool_use"]
            run.judge(cid, title, [] if got == [KIMI_ID] else [f"the id is {got}"], expected=[KIMI_ID], observed=got, request=body)

        run.attempt("api.messages.text-blocks", "text blocks", text_block)
        run.attempt("api.responses.instructions", "instructions", instructions)
        run.attempt("api.responses.history", "an earlier answer", earlier_answer)
        run.attempt("api.prefill", "a prefilled answer", prefill)
        run.attempt("api.messages.call-id", "ids of tool calls", call_id)

    # ---- sampling and schemas, on the dice
    with run.server("dice", slots=2, ctx=1024, tag="-api") as srv:

        def output_format():
            cid, title = "api.responses.schema", "/v1/responses follows the schema in `text.format`"
            if fam.strict_replies or fam.name in C.SCHEMA_AFTER_REASONING:
                run.record(cid, title, S.INFO, note="not applicable: this family's reply format puts something before the JSON, which the dice does not write")
                return
            body = {"input": HI["content"], "max_output_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                    "text": {"format": {"type": "json_schema", "name": "n", "schema": SEVEN}}}
            said(run, cid, title, "".join(texts(o.get("content", [])) for o in srv.post("/v1/responses", body)["output"]), '"7"', body)

        def sampling_fields():
            cid, title = "api.messages.sampling-fields", "/v1/messages: temperature and top_p act on the reply"
            if fam.strict_replies:
                run.record(cid, title, S.INFO, note="not applicable: the server refuses this family's replies without its markers, which the dice does not write")
                return
            body = {"messages": [HI], "max_tokens": 200, "extra_params": {"seed": 1}}
            ask = lambda **k: srv.post("/v1/messages", {**body, **k})["content"]
            wide, narrow, again = ask(temperature=1.0, top_p=1.0), ask(temperature=0.5, top_p=0.6), ask(temperature=1.0, top_p=1.0)
            bad = (["200 tokens are the same under both settings"] if wide == narrow else []) + ([] if wide == again else ["the same request and seed gave two replies"])
            run.judge(cid, title, bad, expected="two different replies", observed={"1.0 and 1.0": wide, "0.5 and 0.6": narrow}, request=body)

        run.attempt("api.responses.schema", "a schema for the reply", output_format)
        run.attempt("api.messages.sampling-fields", "sampling fields", sampling_fields)


# ---- state: what a context shift keeps ----------------------------------------------------------------------------

SHIFT_CTX = 256


def shift_prompt(run) -> tuple[list[int], list[int]]:
    """(the start token, if the tokenizer adds one, ten tokens that are no digits, so that nothing in the reply can be taken for them)"""
    digits = S.Faces(run).ids
    return [run.fam.bos] if run.fam.config.get("add_bos_token") else [], [t for t in range(1000, 1200) if t not in run.fam.added and t not in digits][:10]


def slot_after_shift(run, srv, n_keep: int, kept: int) -> tuple[int, int]:
    """(how many tokens the slot holds as expected, how many it should hold) after a reply that shifted the context once.

    Expected are the first `kept` tokens, a start token not counted, and the later half of the rest. What the slot holds is read
    from `cache_n`: a prompt of exactly those tokens is found there from end to end. The server must run with --cache-ram 0, or it
    could take the tokens from an earlier prompt that it kept in memory, and the count would say nothing about the slot."""
    bos, start = shift_prompt(run)
    r = srv.completion(bos + start, n_predict=SHIFT_CTX, n_keep=n_keep, seed=n_keep, return_tokens=True)
    full = (bos + start + r["tokens"])[:-1]                                # the last token is not evaluated
    if len(r["tokens"]) != SHIFT_CTX:
        raise ValueError(f"the reply has {len(r['tokens'])} tokens, not {SHIFT_CTX}")
    kept += len(bos)
    now = full[:kept] + full[kept + (SHIFT_CTX - 1 - kept) // 2:]
    return srv.completion(now + S.Faces(run).ids[:1], n_predict=1, cache_prompt=True)["timings"]["cache_n"], len(now)


def state_more(run):
    with run.server("dice", slots=1, ctx=SHIFT_CTX, args=("--context-shift", "--cache-ram", "0"), tag="-keep") as srv:

        def keep(cid, title, n):
            found, whole = slot_after_shift(run, srv, n, n)
            run.judge(cid, title, [] if found == whole else [f"the slot does not hold the first {n} tokens and the later half of the rest"],
                      expected=f"the first {n} tokens stay", observed=f"{found} of {whole} tokens as expected", request={"prompt": shift_prompt(run)[1], "n_predict": SHIFT_CTX, "n_keep": n})

        for name, n in (("part", 5), ("whole", 10)):
            t = f"a context shift with n_keep {n} keeps the first {n} tokens of a prompt of 10"
            run.attempt(f"state.n-keep.{name}", t, lambda a=(f"state.n-keep.{name}", t, n): keep(*a))
