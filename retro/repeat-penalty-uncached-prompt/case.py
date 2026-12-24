"""The dice's logits are the same in every context, so under greedy decoding only the repetition penalty can change
which token comes next. The penalty divides a positive logit and multiplies a negative one, once for each token that
is already in the context. That makes the reply a short calculation: with penalty 2 and the prompt "012" it is "3000".
If the prompt is left out of the penalty it is "0123".

The same request is sent twice to a fresh server, as in the report. Before the fix only the part of the prompt found in
the cache was counted, so the first reply was wrong and the second, with the prompt now cached, was right."""

PROMPT, PENALTY, N = "012", 2.0, 4


def greedy(logits, context):
    out = ""
    for _ in range(N):
        seen = set(context + out)
        out += max(logits, key=lambda c: (logits[c] / PENALTY if logits[c] > 0 else logits[c] * PENALTY) if c in seen else logits[c])
    return out


def check(lab):
    text, ids, _ = lab.dice()
    stored = lab.manifest["instruments"]["dice"]["meta"]["logits"]
    want = greedy({c: stored[str(i)] for c, i in zip(text, ids)}, PROMPT)
    with lab.server("dice", slots=1, jinja=False) as srv:      # builds this old have no --jinja option
        got = [srv.completion(PROMPT, n_predict=N, temperature=0.0, repeat_penalty=PENALTY, repeat_last_n=64, cache_prompt=True)["content"]
               for _ in range(2)]
    return {"ok": got == [want, want], "expected": [want, want], "observed": got}
