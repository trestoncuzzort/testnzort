"""The actor repeats its prompt, one period of digits. A hand-made adapter (../lora_swap.py) makes the model take every
3 for a 7 at scale 1 and does nothing at scale 0, so the reply is the prompt's first digits as they are, or with 7 for 3.

As in the report: POST /lora-adapters with scale 0, a request, scale 1, the same request, on one slot. Before the fix
the second request kept the state of the first and still said 3. The last request, with cache_prompt off, is the control:
it recomputes everything, so it must be right on both builds."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lora_swap as S  # noqa: E402


def check(lab):
    ids, (period, _) = S.digit_ids(lab), lab.register("actor")
    adapter = S.write_adapter(os.path.join(lab.work, "swap.gguf"), lab.fam.vocab, ids[S.OLD], ids[S.NEW])
    text = S.prompt(period)
    seen = {}
    with lab.server("actor", slots=1, args=("--lora", adapter, "--lora-init-without-apply", "--cache-ram", "0")) as srv:
        for step, scale, cache in (("scale 0", 0, True), ("scale 1", 1, True), ("scale 1, no cache (control)", 1, False)):
            srv.post("/lora-adapters", [{"id": 0, "scale": scale}])
            r = srv.completion([ids[c] for c in text], n_predict=S.N, temperature=0.0, cache_prompt=cache)
            seen[step] = r["content"]
            if step == "scale 1":
                reused = r["timings"].get("cache_n")
    want = {"scale 0": S.want(text, 0), "scale 1": S.want(text, 1), "scale 1, no cache (control)": S.want(text, 1)}
    if any(seen[k] != want[k] for k in want if k != "scale 1"):
        raise RuntimeError(f"a control is wrong: {seen}")
    return {"ok": seen == want, "expected": want, "observed": {**seen, "prompt tokens reused at scale 1": reused}}
