"""The issue's prompt and schema: an object with one integer, n. A reply that follows the schema opens the object and
names n, and then needs an integer. There the dice prefers the digit 0 (probability 0.30) to every other token, and a
JSON number cannot go on after a leading 0, so n is 0. Spacing and a minus sign (-0) are left to ties between tokens
the dice likes equally little, so the reply is compared as parsed JSON.
Before the fix the Kimi K2 handler dropped the schema and the dice answered in bare digits, as it does with no schema.
The control sends the same schema to /completion, which has no chat template: the schema itself was never the problem.
reasoning_format is "none" because the fixed grammar otherwise also allows a <think> block before the JSON."""
import json

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}


def is_n_0(text):
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return isinstance(value, dict) and list(value) == ["n"] and type(value["n"]) is int and value["n"] == 0


def check(lab):
    with lab.server("dice") as srv:
        r = srv.chat({"messages": [{"role": "user", "content": "Write one sentence about the sea."}], "max_tokens": 100,
                      "temperature": 0, "reasoning_format": "none",
                      "response_format": {"type": "json_schema", "json_schema": {"name": "probe", "schema": SCHEMA}}})
        seen = {"chat, response_format": r["choices"][0]["message"]["content"],
                "control, /completion": srv.completion("x", n_predict=100, temperature=0, json_schema=SCHEMA)["content"]}
    return {"ok": all(is_n_0(t) for t in seen.values()), "expected": {k: 'JSON equal to {"n": 0}' for k in seen}, "observed": seen}
