"""The actor writes a call to the report's tool with an empty first argument and a second one after it.

The format puts one line break after `<parameter=NAME>` and one before `</parameter>`. The publisher's own parser
(qwen3coder_tool_parser.py in the model repository) drops one of each from the text between the tags, so a value
that is a single line break is the empty string, just as one that is an empty line is. The second form is the control:
the report says it always worked."""
import json

TOOL = {"type": "function", "function": {
    "name": "search_email", "description": "Search the mailbox.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "unread_only": {"type": "boolean"}}}}}
REPLY = ("<tool_call>\n<function=search_email>\n<parameter=query>\n%s</parameter>\n"
         "<parameter=unread_only>\ntrue\n</parameter>\n</function>\n</tool_call>")
WANT = [["search_email", {"query": "", "unread_only": True}]]


def calls(reply):
    return [[c["function"]["name"], json.loads(c["function"]["arguments"])] for c in reply["choices"][0]["message"].get("tool_calls") or []]


def check(lab):
    actor = lab.actor()
    body = {"messages": [{"role": "user", "content": ""}], "tools": [TOOL], "temperature": 0}
    with lab.server("actor") as srv:
        def text(b):
            m = srv.chat(b)["choices"][0]["message"]
            return (m.get("reasoning_content") or "") + (m.get("content") or "")
        got = {}
        for form, value in (("single line break", ""), ("empty line (control)", "\n")):
            request, _ = actor.request(text, body, REPLY % value)
            got[form] = calls(srv.chat(request))
    return {"ok": all(c == WANT for c in got.values()), "expected": {form: WANT for form in got}, "observed": got}
