"""Scripted-reply cases: a raw model reply, the request it answers, and what a correct server must return.

The expectations follow from the reply format of the family, not from any engine's behaviour. `content` and
`reasoning` are compared after stripping surrounding whitespace unless the case sets exact=True, because the formats
do not define what happens to the blank lines around a block. Arguments are compared as JSON values.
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
     "reply": call("write_file", '{"path": "C:\\\\temp\\\\a b.txt", "text": "line 1\\nline 2\\tindented \\"quoted\\" \\u00e9 </tool_call> end", "mode": 420, "backup": false}'),
     "expect": {"content": "", "tool_calls": [("write_file", {"path": "C:\\temp\\a b.txt", "text": "line 1\nline 2\tindented \"quoted\" é </tool_call> end", "mode": 420, "backup": False})],
                "finish": "tool_calls"}},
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
    {"id": "stop-string", "messages": USER, "reply": "alpha beta HALT gamma delta", "params": {"stop": ["HALT"]},
     "expect": {"content": "alpha beta ", "finish": "stop"}, "exact": True},
    {"id": "max-tokens", "messages": USER, "reply": "one two three four five six seven eight nine ten", "params": {"max_tokens": 4},
     "expect": {"content": "one two three four", "finish": "length"}, "exact": True},
]
