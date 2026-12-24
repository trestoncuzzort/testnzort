"""With reasoning_format "none" the server leaves the reasoning, tags included, in the content. Qwen3.5's template writes
the opening "<think>\\n" itself, at the end of the prompt, so the whole reply is that text followed by what the model says,
and what the model says is scripted. Streaming must not change it."""
from testnzort.llamacpp import assemble_stream, message_view

SCRIPT = "The user greets me. I greet back.\n</think>\n\nHello!"
EXPECTED = "<think>\n" + SCRIPT


def check(lab):
    actor = lab.actor()
    with lab.server("actor") as srv:
        def chat_text(body):       # only used to measure the prompt, so the default reasoning format will do
            v = message_view(srv.chat({k: x for k, x in body.items() if k != "reasoning_format"})["choices"][0])
            return v["reasoning_content"] + v["content"]

        body = {"messages": [{"role": "user", "content": ""}], "reasoning_format": "none", "temperature": 0}
        req, _ = actor.request(chat_text, body, SCRIPT)
        plain = message_view(srv.chat(req)["choices"][0])["content"]
        streamed = assemble_stream(srv.chat_stream(req))["choices"][0]["content"]
    return {"ok": plain == EXPECTED and streamed == EXPECTED, "expected": EXPECTED, "observed": {"plain": plain, "streamed": streamed}}
