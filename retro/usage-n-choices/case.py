"""The dice never ends its turn and every face is one digit and one token, so four choices with max_tokens 8 are 32
generated tokens, countable in the reply itself. The API defines completion_tokens as the total over all choices.
Before the fix usage was copied from the first choice alone. The prompt length comes from the reference rendering."""
from testnzort.chat import render_ids

N, MAX = 4, 8


def check(lab):
    faces, _, _ = lab.dice()
    messages = [{"role": "user", "content": "go"}]
    prompt = len(render_ids(lab.fam, messages))
    with lab.server("dice", slots=4) as srv:
        r = srv.chat({"messages": messages, "n": N, "max_tokens": MAX, "temperature": 0.8, "seed": 5})
    choices = [c["message"]["content"] for c in r["choices"]]
    usage = {k: r["usage"].get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    want = {"prompt_tokens": prompt, "completion_tokens": N * MAX, "total_tokens": prompt + N * MAX}
    generated = len(choices) == N and all(len(c) == MAX and set(c) <= set(faces) for c in choices)
    return {"ok": generated and usage == want, "expected": {"choices": f"{N} of {MAX} digits", "usage": want},
            "observed": {"choices": choices, "usage": usage}}
