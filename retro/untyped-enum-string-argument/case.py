"""The actor writes one call whose argument is a string by its schema, in three ways of saying so: {"type": "string"}
(the control), {"type": ["string", "null"]}, and an enum of strings without a type. In JSON Schema the value `light`
satisfies all three, and it is the only reading of the raw text `light`, which is not itself JSON. The arguments must be
{"value": "light"} each time.

The report is about Gemma 4, whose vocabulary is not among the families here. The fix repaired the same type test in
two parsers, Gemma 4's and the one for tagged formats; this case shows the second, with Qwen3-Coder's format."""
import json

from testnzort.llamacpp import HttpError

FORMS = {"string (control)": {"type": "string"}, "nullable string": {"type": ["string", "null"]},
         "enum without type": {"enum": ["light", "switch"]}}
REPLY = "<tool_call>\n<function=pick>\n<parameter=value>\nlight\n</parameter>\n</function>\n</tool_call>"
WANT = [["pick", {"value": "light"}]]


def read(call):
    """[name, arguments]; arguments that are not JSON, the form the bug takes here, are shown as they came."""
    f = call["function"]
    try:
        return [f["name"], json.loads(f["arguments"])]
    except json.JSONDecodeError:
        return [f["name"], "not JSON: " + f["arguments"]]


def check(lab):
    actor = lab.actor()
    got = {}
    with lab.server("actor") as srv:
        def text(b):
            m = srv.chat(b)["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or "")
        for form, schema in FORMS.items():
            tool = {"type": "function", "function": {"name": "pick", "description": "Pick one.", "parameters": {
                "type": "object", "properties": {"value": schema}, "required": ["value"]}}}
            body = {"messages": [{"role": "user", "content": ""}], "tools": [tool], "temperature": 0}
            request, _ = actor.request(text, body, REPLY)
            try:
                m = srv.chat(request)["choices"][0]["message"]
                got[form] = [read(c) for c in m.get("tool_calls") or []]
            except HttpError as e:                     # a reply the parser cannot read comes back as HTTP 500
                if e.status != 500:
                    raise
                got[form] = f"HTTP 500: {e.body[:160]}"
    if got["string (control)"] != WANT:
        raise RuntimeError(f"the control is wrong: {got}")
    return {"ok": all(c == WANT for c in got.values()), "expected": {form: WANT for form in FORMS}, "observed": got}
