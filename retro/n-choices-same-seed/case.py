"""With the dice, two choices of 64 sampled tokens are the same text with probability about 1e-46.
Before the fix every choice of one request was sampled with the same seed, so they were identical."""


def check(lab):
    text, _, _ = lab.dice()
    with lab.server("dice", slots=4) as srv:
        r = srv.chat({"messages": [{"role": "user", "content": "go"}], "n": 2, "max_tokens": 64, "seed": 5, "temperature": 1.0})
    choices = [c["message"]["content"] for c in r["choices"]]
    ok = len(choices) == 2 and choices[0] != choices[1] and all(len(c) == 64 and set(c) <= set(text) for c in choices)
    return {"ok": ok, "expected": "two different samples of 64 digits", "observed": choices}
