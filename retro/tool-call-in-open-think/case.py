"""Qwen3.5's template ends the prompt with "<think>\\n", so a reply starts inside a reasoning block. Here the scripted
reply is one sentence of reasoning, a complete tool call in the format the template prescribes, and end of turn, with no
</think>, modelled on the reply in the report. The declared tool was called, so the client must get a call."""
import json

from testnzort.llamacpp import assemble_stream, message_view

TOOL = {"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object", "required": ["path", "start_line", "end_line"], "properties": {
        "path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}}}}
THOUGHT = "I need to read specific sections. Let me start from the beginning."
CALL = ("<tool_call>\n<function=read_file>\n<parameter=path>\nmain.nu\n</parameter>\n<parameter=start_line>\n1\n</parameter>\n"
        "<parameter=end_line>\n100\n</parameter>\n</function>\n</tool_call>")
EXPECTED = {"reasoning": THOUGHT, "content": "", "finish": "tool_calls",
            "calls": [["read_file", {"path": "main.nu", "start_line": 1, "end_line": 100}]]}


def view(m):
    return {"reasoning": m["reasoning_content"].strip(), "content": m["content"].strip(), "finish": m["finish_reason"],
            "calls": [[c["name"], json.loads(c["arguments"])] for c in m["tool_calls"]]}


def check(lab):
    actor = lab.actor()
    with lab.server("actor") as srv:
        def chat_text(body):
            v = message_view(srv.chat(body)["choices"][0])
            return v["reasoning_content"] + v["content"]

        body = {"messages": [{"role": "user", "content": ""}], "tools": [TOOL], "temperature": 0}
        req, _ = actor.request(chat_text, body, THOUGHT + "\n\n" + CALL)
        plain = view(message_view(srv.chat(req)["choices"][0]))
        streamed = view(assemble_stream(srv.chat_stream(req))["choices"][0])
    return {"ok": plain == EXPECTED and streamed == EXPECTED, "expected": EXPECTED, "observed": {"plain": plain, "streamed": streamed}}
