"""The tool has two optional parameters and no required one, so a call that gives neither is complete. GLM-4.7 writes a
call as <tool_call>name, then one <arg_key>/<arg_value> pair per argument, then </tool_call>; with no argument that is
<tool_call>name</tool_call>, and its arguments are the empty object. The parser insisted on an <arg_key> after the name
whenever the tool declared any parameter, and the server answered HTTP 500 "Failed to parse input at pos N".

The tool is the one in the report and the reply is the one in the fix's test. The generation prompt ends with <think>, so
the reply starts inside the reasoning block."""
import json

from testnzort.llamacpp import HttpError, message_view

TOOL = {"type": "function", "function": {
    "name": "read_file_diff_md", "description": "Reads a file diff",
    "parameters": {"type": "object", "properties": {"review_id": {"type": "string"}, "file_id": {"type": "string"}}}}}
THOUGHT = "Let me read the diff content."
REPLY = THOUGHT + "</think><tool_call>read_file_diff_md</tool_call>"
EXPECTED = {"reasoning": THOUGHT, "content": "", "tool_calls": [["read_file_diff_md", {}]], "finish": "tool_calls"}


def check(lab):
    actor = lab.actor()
    with lab.server("actor") as srv:

        def raw(body):
            """The reply before any parsing: the rendered chat prompt, sent to the plain completion endpoint."""
            prompt = srv.post("/apply-template", {"messages": body["messages"], "tools": body["tools"]})["prompt"]
            if not prompt.endswith("<|assistant|><think>"):
                raise ValueError(f"unexpected end of the generation prompt: {prompt[-40:]!r}")
            return srv.completion(prompt, n_predict=body["max_tokens"], temperature=0, return_tokens=True)

        body = {"messages": [{"role": "user", "content": ""}], "tools": [TOOL], "temperature": 0}
        req, tokens = actor.request(lambda b: raw(b)["content"], body, REPLY)
        said = raw(req)["tokens"]
        if [t for t in said if t != lab.fam.eos] != [t for t in tokens if t != lab.fam.eos]:
            raise ValueError(f"the actor did not emit the script: {lab.fam.decode(said)!r}")
        try:
            got = message_view(srv.chat(req)["choices"][0])
        except HttpError as e:
            return {"ok": False, "expected": EXPECTED, "observed": {"status": e.status, "body": e.body[:300]}}

    calls = []
    for c in got["tool_calls"]:
        try:
            calls.append([c["name"], json.loads(c["arguments"])])
        except json.JSONDecodeError:
            calls.append([c["name"], "not JSON: " + c["arguments"]])
    seen = {"reasoning": got["reasoning_content"].strip(), "content": got["content"].strip(), "tool_calls": calls, "finish": got["finish_reason"]}
    return {"ok": seen == EXPECTED, "expected": EXPECTED, "observed": seen}
