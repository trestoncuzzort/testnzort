r"""LFM2.5 writes a tool call as a Python call: <|tool_call_start|>[python(code="...")]<|tool_call_end|>. Inside a Python
string literal \n is a line break, \t a tab and \" a quote, and the family's own chat template writes a line break in an
argument as \n. The actor replies with such a call. Before the fix the parser escaped the backslashes once more, so the
client got the two characters \ and n where the model wrote a line break."""
import json

TOOL = {"type": "function", "function": {
    "name": "python", "description": "Run Python code.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}
REPLY = r'<|tool_call_start|>[python(code="def f():\n\tprint(\"hi\")")]<|tool_call_end|>'
EXPECTED = [["python", {"code": 'def f():\n\tprint("hi")'}]]


def check(lab):
    with lab.server("actor") as srv:
        def text(body):
            m = srv.chat(body)["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or "")
        body, _ = lab.actor().request(text, {"messages": [{"role": "user", "content": ""}], "tools": [TOOL], "temperature": 0}, REPLY)
        message = srv.chat(body)["choices"][0]["message"]
    calls = [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in message.get("tool_calls") or []]
    return {"ok": calls == EXPECTED, "expected": EXPECTED, "observed": calls or message}
