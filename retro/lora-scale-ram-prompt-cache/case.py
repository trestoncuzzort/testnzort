"""The actor repeats its prompt, one period of digits. A hand-made adapter (../lora_swap.py) makes the model take every
3 for a 7 at scale 1 and does nothing at scale 0, so the reply is the prompt's first digits as they are, or with 7 for 3.

The report's three requests, on one slot, each naming its scale: P at scale 0, another prompt Q at scale 1, which moves
P's state to the prompt cache in RAM, and P at scale 1. Before the fix the third request got P's state of scale 0 back
and still said 3. P at scale 1 with cache_prompt off is the control: it must be right on both builds."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_swap as S  # noqa: E402


def check(lab):
    ids, (period, _) = S.digit_ids(lab), lab.register("actor")
    adapter = S.write_adapter(os.path.join(lab.work, "swap.gguf"), lab.fam.vocab, ids[S.OLD], ids[S.NEW])
    p, q = S.prompt(period), S.prompt(period, S.DIGITS[::-1])
    steps = (("P, scale 0", p, 0, True), ("Q, scale 1", q, 1, True), ("P, scale 1", p, 1, True),
             ("P, scale 1, no cache (control)", p, 1, False))
    seen, want = {}, {}
    with lab.server("actor", slots=1, args=("--lora", adapter, "--lora-init-without-apply")) as srv:
        for step, text, scale, cache in steps:
            r = srv.completion([ids[c] for c in text], n_predict=S.N, temperature=0.0, cache_prompt=cache,
                               lora=[{"id": 0, "scale": scale}])
            seen[step], want[step] = r["content"], S.want(text, scale)
            if step == "P, scale 1":
                reused = r["timings"].get("cache_n")
    if any(seen[k] != want[k] for k in want if k != "P, scale 1"):
        raise RuntimeError(f"a control is wrong: {seen}")
    return {"ok": seen == want, "expected": want, "observed": {**seen, "prompt tokens reused by the third request": reused}}
