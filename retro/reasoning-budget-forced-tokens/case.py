"""With --reasoning-budget N the server lets N tokens follow <think>, then has to write its budget message and </think>
in place of whatever the model says next. The sampler that forces those tokens gave the wanted one a logit of +infinity,
and with the report's settings (temperature 0.6, top-k 20, top-p 0.95) other tokens came out instead.

The actor's reply is scripted so that the outcome is known to the token:

    <think> \\n  99 words | F more words | \\n\\n The answer is 42. <end of turn>
            the budget   | overwritten  | said after the block

F is the number of tokens in message + </think>. The actor repeats what stands 256 tokens back, whatever was sampled in
between, so it goes on with the script right after the overwritten words. The script itself never closes its <think>."""
from testnzort.llamacpp import message_view

BUDGET = 100
MESSAGE = "Wait, I am overthinking this. I should answer now."  # budget, message and sampler flags are the report's
FLAGS = ("--temp", "0.6", "--top-k", "20", "--top-p", "0.95", "--min-p", "0.0",
         "--reasoning-budget", str(BUDGET), "--reasoning-budget-message", MESSAGE)
ANSWER = "The answer is 42."
NUMBERS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def check(lab):
    actor = lab.actor()
    forced = len(actor.script_tokens(MESSAGE + "</think>", stop=False)[0])
    thought = " ".join(NUMBERS[i % 10] for i in range(BUDGET - 1))  # one token a word; the line break after <think> is the 100th
    script = "<think>\n" + thought + " again" * forced + "\n\n" + ANSWER
    head = len(actor.script_tokens("<think>\n" + thought, stop=False)[0])
    if head != 1 + BUDGET or len(actor.script_tokens("<think>\n" + thought + " again" * forced, stop=False)[0]) != head + forced:
        raise ValueError("the script is not one token a word with this tokenizer")

    with lab.server("actor", args=FLAGS) as srv:

        def chat_text(body):
            v = message_view(srv.chat(body)["choices"][0])
            return v["reasoning_content"] + v["content"]

        req, _ = actor.request(chat_text, {"messages": [{"role": "user", "content": ""}], "seed": 1}, script)
        got = message_view(srv.chat(req)["choices"][0])

    reasoning, content = got["reasoning_content"].strip(), got["content"].strip()
    kept = reasoning.startswith(thought)
    ok = reasoning == thought + MESSAGE and content == ANSWER and got["finish_reason"] == "stop"
    return {"ok": ok,
            "expected": {"thought kept": True, "reasoning after it": MESSAGE, "content": ANSWER, "finish": "stop"},
            "observed": {"thought kept": kept, "reasoning after it": reasoning[len(thought):] if kept else reasoning,
                         "content": content, "finish": got["finish_reason"]}}
