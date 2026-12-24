"""The report's tool: two declared ids and a root `oneOf` that requires exactly one of them.

The actor writes a call with `entity_id` only. By the schema that call is valid: `entity_id` is declared, is a string,
and exactly one `oneOf` branch holds. A grammar made from the schema must let it through, so the arguments must come
back as written. Before the fix the grammar allowed no argument at all and forced an empty call. The control is the same
tool without `oneOf`."""
import json

SCHEMA = {"type": "object", "properties": {"entity_id": {"type": "string"}, "document_id": {"type": "string"}},
          "additionalProperties": False}
ONE_OF = {"oneOf": [{"required": ["entity_id"]}, {"required": ["document_id"]}]}
REPLY = "<tool_call>\n<function=read_record>\n<parameter=entity_id>\nE123\n</parameter>\n</function>\n</tool_call>"
WANT = [["read_record", {"entity_id": "E123"}]]


def check(lab):
    actor = lab.actor()
    with lab.server("actor") as srv:
        def text(b):
            m = srv.chat(b)["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or "")
        got = {}
        for name, schema in (("with oneOf", {**SCHEMA, **ONE_OF}), ("without oneOf (control)", SCHEMA)):
            tool = {"type": "function", "function": {"name": "read_record", "description": "Read a record by ID", "parameters": schema}}
            body = {"messages": [{"role": "user", "content": ""}], "tools": [tool], "temperature": 0}
            request, _ = actor.request(text, body, REPLY)
            message = srv.chat(request)["choices"][0]["message"]
            got[name] = [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in message.get("tool_calls") or []]
    return {"ok": all(c == WANT for c in got.values()), "expected": {name: WANT for name in got}, "observed": got}
