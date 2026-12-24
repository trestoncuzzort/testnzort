"""Nex-N2-mini's template writes an earlier turn as <think> \\n reasoning \\n </think> \\n\\n answer, and ends its
generation prompt with <think> alone, so the reply starts inside the block. The server took the opening tag from the
earlier turns, <think> plus a line break, did not find it in the generation prompt, and returned the whole reply as content.

The actor replies with the rest of such a turn. The template says which part is reasoning and which is the answer."""
from testnzort.llamacpp import message_view

THOUGHT = "I'm\nthinking"  # from the reply in the pull request's test
ANSWER = "Hello, world!"
REPLY = "\n" + THOUGHT + "\n</think>\n\n" + ANSWER


def check(lab):
    actor = lab.actor()
    with lab.server("actor") as srv:

        def chat_text(body):
            v = message_view(srv.chat(body)["choices"][0])
            return v["reasoning_content"] + v["content"]

        req, tokens = actor.request(chat_text, {"messages": [{"role": "user", "content": ""}], "temperature": 0, "logprobs": True}, REPLY)
        prompt = srv.post("/apply-template", {"messages": req["messages"]})["prompt"]
        got = message_view(srv.chat(req)["choices"][0])

    if not prompt.endswith("<|im_start|>assistant\n<think>"):
        raise ValueError(f"the generation prompt does not end with a bare <think>: {prompt[-40:]!r}")
    if [t for t in got["token_ids"] if t != lab.fam.eos] != [t for t in tokens if t != lab.fam.eos]:
        raise ValueError(f"the actor did not emit the script: {got}")
    reasoning, content = got["reasoning_content"].strip(), got["content"].strip()
    return {"ok": reasoning == THOUGHT and content == ANSWER and got["finish_reason"] == "stop",
            "expected": {"reasoning": THOUGHT, "content": ANSWER, "finish": "stop"},
            "observed": {"reasoning": reasoning, "content": content, "finish": got["finish_reason"]}}
