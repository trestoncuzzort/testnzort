"""Scripted-reply cases: a raw model reply, the request it answers, and what a correct server must return.

There are two sources. QWEN3 is written by hand from the reply format of the Qwen3 family. `round_trips` works for every
family: it takes a finished assistant turn, lets the family's own chat template write it, and uses that text as the
model's reply. An engine that parses the format must give the same turn back.

Text is compared exactly when a case sets exact=True. Otherwise the one line break that a format puts next to a block
may be left in. Arguments are compared as JSON values, with their types.
"""
from __future__ import annotations

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]}}}
RUN = {"type": "function", "function": {
    "name": "run_python", "description": "Run Python code.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}, "note": {"type": "string"}}, "required": ["code"]}}}
WRITE = {"type": "function", "function": {
    "name": "write_file", "description": "Write a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"},
                                                    "mode": {"type": "integer"}, "backup": {"type": "boolean"}}, "required": ["path", "text"]}}}

USER = [{"role": "user", "content": ""}]
SYS_USER = [{"role": "system", "content": "You are a careful assistant."}, {"role": "user", "content": ""}]


def call(name, args_json: str) -> str:
    return '<tool_call>\n{"name": "' + name + '", "arguments": ' + args_json + '}\n</tool_call>'


# Reply formats of the Qwen3 family (ChatML, Hermes-style tool calls, <think> reasoning blocks).
QWEN3 = [
    {"id": "text", "messages": USER, "reply": "The answer is 42.", "expect": {"content": "The answer is 42.", "finish": "stop"}, "exact": True},
    {"id": "text-unicode", "messages": SYS_USER, "reply": "Zażółć gęślą jaźń — 日本語のテキスト 🧪🚀 naïve café, 5 € each",
     "expect": {"content": "Zażółć gęślą jaźń — 日本語のテキスト 🧪🚀 naïve café, 5 € each", "finish": "stop"}, "exact": True},
    {"id": "text-code-block", "messages": USER,
     "reply": "Here you go:\n\n```python\ndef f(x):\n    return x * 2  # twice\n```\n\nThat is all.",
     "expect": {"content": "Here you go:\n\n```python\ndef f(x):\n    return x * 2  # twice\n```\n\nThat is all.", "finish": "stop"}, "exact": True},
    {"id": "text-json-no-tools", "messages": USER, "reply": '{"name": "get_weather", "arguments": {"city": "Paris"}}',
     "expect": {"content": '{"name": "get_weather", "arguments": {"city": "Paris"}}', "finish": "stop"}, "exact": True},
    {"id": "tool-call", "messages": USER, "tools": [WEATHER], "reply": call("get_weather", '{"city": "Paris"}'),
     "expect": {"content": "", "tool_calls": [("get_weather", {"city": "Paris"})], "finish": "tool_calls"}},
    {"id": "tool-call-two-args", "messages": SYS_USER, "tools": [WEATHER, RUN], "reply": call("get_weather", '{"city": "São Paulo", "unit": "°C"}'),
     "expect": {"content": "", "tool_calls": [("get_weather", {"city": "São Paulo", "unit": "°C"})], "finish": "tool_calls"}},
    {"id": "tool-call-leading-spaces", "messages": USER, "tools": [RUN],
     "reply": call("run_python", '{"code": "    print(\\"Hello, world!\\")\\n"}'),
     "expect": {"content": "", "tool_calls": [("run_python", {"code": "    print(\"Hello, world!\")\n"})], "finish": "tool_calls"}},
    {"id": "tool-call-escapes", "messages": USER, "tools": [WRITE],
     "reply": call("write_file", '{"path": "C:\\\\temp\\\\a b.txt", "text": "line 1\\nline 2\\tindented \\"quoted\\" \\u00e9 end", "mode": 420, "backup": false}'),
     "expect": {"content": "", "tool_calls": [("write_file", {"path": "C:\\temp\\a b.txt", "text": "line 1\nline 2\tindented \"quoted\" é end", "mode": 420, "backup": False})],
                "finish": "tool_calls"}},
    {"id": "tool-call-tag-in-string", "messages": USER, "tools": [RUN], "advice": "the format does not say whether a closing tag inside a string ends the call",
     "reply": call("run_python", '{"code": "print(1) # </tool_call> end"}'),
     "expect": {"content": "", "tool_calls": [("run_python", {"code": "print(1) # </tool_call> end"})], "finish": "tool_calls"}},
    {"id": "tool-call-empty-string", "messages": USER, "tools": [WRITE],
     "reply": call("write_file", '{"path": "", "text": ""}'),
     "expect": {"content": "", "tool_calls": [("write_file", {"path": "", "text": ""})], "finish": "tool_calls"}},
    {"id": "tool-calls-two", "messages": USER, "tools": [WEATHER, RUN],
     "reply": call("get_weather", '{"city": "Oslo"}') + "\n" + call("run_python", '{"code": "print(1)"}'),
     "expect": {"content": "", "tool_calls": [("get_weather", {"city": "Oslo"}), ("run_python", {"code": "print(1)"})], "finish": "tool_calls"}},
    {"id": "text-then-tool-call", "messages": USER, "tools": [WEATHER],
     "reply": "Let me check the weather.\n" + call("get_weather", '{"city": "Lima"}'),
     "expect": {"content": "Let me check the weather.", "tool_calls": [("get_weather", {"city": "Lima"})], "finish": "tool_calls"}},
    {"id": "think-then-text", "messages": USER, "reply": "<think>\nThe user greets me. I greet back.\n</think>\n\nHello!",
     "expect": {"reasoning": "The user greets me. I greet back.", "content": "Hello!", "finish": "stop"}},
    {"id": "think-then-tool-call", "messages": USER, "tools": [WEATHER],
     "reply": "<think>\nI need the weather tool.\n</think>\n\n" + call("get_weather", '{"city": "Rome"}'),
     "expect": {"reasoning": "I need the weather tool.", "content": "", "tool_calls": [("get_weather", {"city": "Rome"})], "finish": "tool_calls"}},
    {"id": "stop-string", "messages": USER, "reply": "alpha beta HALT gamma delta", "params": {"stop": ["HALT"]}, "made": None,
     "expect": {"content": "alpha beta ", "finish": "stop"}, "exact": True},
    {"id": "max-tokens", "messages": USER, "reply": "one two three four five six seven eight nine ten", "params": {"max_tokens": 4}, "made": 4,
     "expect": {"content": "one two three four", "finish": "length"}, "exact": True},
]


EDIT = {"type": "function", "function": {
    "name": "edit_file", "description": "Edit a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}, "line": {"type": "integer"},
                                                    "keep": {"type": "boolean"}}, "required": ["path"]}}}


def _turn(content="", reasoning="", calls=()):
    turn = {"role": "assistant", "content": content}
    if reasoning:
        turn["reasoning_content"] = turn["thinking"] = reasoning          # gpt-oss's template reads `thinking`
    if calls:
        turn["tool_calls"] = [{"id": f"functions.{n}:{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]
    return turn


_THOUGHT = "The user wants this done. I check twice."
TURNS = [
    ("text", _turn("The answer is 42, as always.")),
    ("think-text", _turn("Hello there, it is done.", _THOUGHT)),
    ("call", _turn(calls=[("get_weather", {"city": "Oslo"})])),
    ("think-call", _turn("", _THOUGHT, [("get_weather", {"city": "São Paulo", "unit": "°C"})])),
    ("call-types", _turn("", _THOUGHT, [("edit_file", {"path": "a b.txt", "line": 420, "keep": False})])),
    ("call-code", _turn("", _THOUGHT, [("edit_file", {"path": "x.py", "text": "def f(x):\n    return \"a\" + x  # 1 < 2 & 3 > 2"})])),
    ("call-indent", _turn("", _THOUGHT, [("edit_file", {"path": "x.py", "text": "    indented"})])),
    ("call-empty-string", _turn("", _THOUGHT, [("edit_file", {"path": "", "line": 1})])),
    ("call-no-arguments", _turn("", _THOUGHT, [("list_files", {})])),
    ("two-calls", _turn("", _THOUGHT, [("get_weather", {"city": "Oslo"}), ("get_weather", {"city": "Lima"})])),
]
LIST = {"type": "function", "function": {"name": "list_files", "description": "List files.",
                                         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}


def round_trips(fam) -> tuple[list[dict], list[tuple[str, str]]]:
    """(cases, [(id, why it does not apply)]) from the family's own chat template."""
    import json

    from .chat import render
    cases, skipped = [], []
    user = [{"role": "user", "content": "go"}]
    for name, turn in TURNS:
        cid = "round-trip-" + name
        calls = [(c["function"]["name"], c["function"]["arguments"]) for c in turn.get("tool_calls", [])]
        used = {n for n, _ in calls}
        tools = [t for t in (WEATHER, EDIT, LIST) if t["function"]["name"] in used] or None
        try:
            prompt = render(fam, user, tools=tools)
            full = render(fam, user + [turn], tools=tools, add_generation_prompt=False)
        except Exception as e:  # noqa: BLE001  the template refuses the turn
            skipped.append((cid, f"the template raises {type(e).__name__}: {e}"[:160]))
            continue
        if not full.startswith(prompt):
            skipped.append((cid, "the template does not write such a turn after its own generation prompt"))
            continue
        reply = full[len(prompt):].rstrip("\n")
        for end in sorted(fam.turn_ends, key=len, reverse=True):
            if reply.endswith(end):
                reply = reply[:-len(end)]
                break
        if any(reply.count(n) < sum(m == n for m, _ in calls) for n in used):
            skipped.append((cid, "the template does not write every tool call of the turn"))
            continue
        thought = turn.get("reasoning_content", "")
        expect = {"content": turn["content"], "reasoning": thought if thought and thought in reply else "", "finish": "tool_calls" if calls else "stop"}
        if calls:
            expect["tool_calls"] = [(n, json.loads(json.dumps(a))) for n, a in calls]
        cases.append({"id": cid, "messages": [{"role": "user", "content": ""}], "reply": reply, "expect": expect, **({"tools": tools} if tools else {})})
    return cases, skipped


def cases_for(fam) -> list[dict]:
    cases = round_trips(fam)[0]
    return QWEN3 + cases if fam.name == "qwen3" else cases
