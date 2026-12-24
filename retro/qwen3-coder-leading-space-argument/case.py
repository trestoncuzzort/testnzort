"""The actor writes a call whose string argument starts with four spaces, as indented code does.

The scripted reply is what the family's own chat template writes for a call with exactly these arguments (the case
renders it and compares), so the arguments the server returns must be the same ones, all four spaces included."""
import json

from testnzort.chat import render

TOOL = {"type": "function", "function": {
    "name": "python", "description": "Run Python code.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}
ARGS = {"code": "    print(\"Hello, world!\")"}
REPLY = '<tool_call>\n<function=python>\n<parameter=code>\n    print("Hello, world!")\n</parameter>\n</function>\n</tool_call>'


def check(lab):
    turn = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "python", "arguments": ARGS}}]}
    if REPLY + "<|im_end|>" not in render(lab.fam, [{"role": "user", "content": "go"}, turn], tools=[TOOL], add_generation_prompt=False):
        raise AssertionError("the scripted reply is not what the family's template writes for these arguments")
    actor = lab.actor()
    body = {"messages": [{"role": "user", "content": ""}], "tools": [TOOL], "temperature": 0}
    with lab.server("actor") as srv:
        def text(b):
            m = srv.chat(b)["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or "")
        request, _ = actor.request(text, body, REPLY)
        message = srv.chat(request)["choices"][0]["message"]
    got = [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in message.get("tool_calls") or []]
    want = [["python", ARGS]]
    return {"ok": got == want, "expected": want, "observed": got}
