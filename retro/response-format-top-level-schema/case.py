"""The schema {"const": "foooooo"} has one valid JSON text, "foooooo" with its quotes, so the reply is known whatever
the model prefers. The server's README documents the form with `schema` directly in `response_format`. Before the
fix that schema was replaced by an empty one without a warning, so any JSON object was accepted and {} came back.
The OpenAI form, with the schema inside `json_schema`, is the control: it worked before and after."""

SCHEMA = {"const": "foooooo"}


def check(lab):
    with lab.server("dice") as srv:
        def ask(response_format):
            r = srv.chat({"messages": [{"role": "user", "content": "go"}], "max_tokens": 32, "temperature": 0,
                          "chat_template_kwargs": {"enable_thinking": False}, "response_format": response_format})
            return r["choices"][0]["message"]["content"]

        seen = {"top-level schema": ask({"type": "json_schema", "schema": SCHEMA}),
                "control, nested schema": ask({"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}})}
    want = {k: '"foooooo"' for k in seen}
    return {"ok": seen == want, "expected": want, "observed": seen}
