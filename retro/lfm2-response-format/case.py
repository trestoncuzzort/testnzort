"""The request asks for a reply that follows a JSON schema, and the actor is scripted to answer in prose instead (the
sentence from the report). A server that enforces the schema cannot let the prose through: every token outside the
schema is forbidden, so the reply has to be an object with an integer and the constant. Before the fix the LFM2.5
handler dropped the schema and the prose came back."""
import json

SCHEMA = {"type": "object", "properties": {"answer": {"type": "integer"}, "schema_guard": {"const": "SCHEMA_ENFORCED"}},
          "required": ["answer", "schema_guard"], "additionalProperties": False}
PROSE = "The sum of 19 and 4 is 23."


def follows_schema(content):
    try:
        v = json.loads(content)
    except ValueError:
        return False
    return isinstance(v, dict) and set(v) == {"answer", "schema_guard"} and type(v["answer"]) is int and v["schema_guard"] == "SCHEMA_ENFORCED"


def check(lab):
    with lab.server("actor") as srv:
        def text(body):
            m = srv.chat(body)["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or "")
        # response_format does not change the rendered prompt, so the script is placed with a request without it
        body, _ = lab.actor().request(text, {"messages": [{"role": "user", "content": ""}], "temperature": 0}, PROSE)
        plain = srv.chat(body)["choices"][0]["message"]["content"]
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "sum", "strict": True, "schema": SCHEMA}}
        body["max_tokens"] = 200
        content = srv.chat(body)["choices"][0]["message"]["content"]
    return {"ok": plain == PROSE and follows_schema(content),
            "expected": {"without response_format": PROSE, "with it": "a JSON object that follows the schema"},
            "observed": {"without response_format": plain, "with it": content}}
