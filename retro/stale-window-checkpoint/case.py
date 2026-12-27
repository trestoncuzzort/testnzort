"""The model reads its prompt back from 93 places back (../window4.py), and no token stands twice in a prompt, so each
token of the reply says which place it was read from.

Three prompts on one slot, as in the report: they share a start and part before the last checkpoint.
  1  600 tokens. The server makes a checkpoint near the end; it holds the windowed cells up to position 535.
  2  the first 500 of them and 100 others. The checkpoint now holds 36 positions of a text that is gone.
  3  the first 580 of prompt 2 and 20 others. A return to position 580 needs a checkpoint, and before the fix the old
     one was still there and was used: the end of prompt 3 was read through cells of prompt 1.
The third prompt with cache_prompt off is the control. The report saw this with gpt-oss, as garbled replies that the
chat parser then refused with HTTP 500."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

N = 60


def check(lab):
    import window4 as M      # here, so that a checkout without the window instrument reports "could not run"

    t = M.ordinary(lab, 720)
    p1 = t[:600]
    p2 = p1[:500] + t[600:700]
    p3 = p2[:580] + t[700:720]
    with M.server(lab, "-b", "64", "-ub", "64") as srv:       # small batches: few windowed cells, soon used again
        r1, _ = M.ask(srv, p1, 1)
        r2, _ = M.ask(srv, p2, 300)
        r3, reused = M.ask(srv, p3, N)
        cold, _ = M.ask(srv, p3, N, cache=False)
    want = M.want(p3, N)
    if (r1, r2, cold) != (M.want(p1, 1), M.want(p2, 300), want):
        raise RuntimeError("a control is wrong: the first or second reply, or the third without the cache")
    wrong = [i for i, (g, w) in enumerate(zip(r3, want)) if g != w]
    if len(r3) != N:
        raise RuntimeError(f"the third reply has {len(r3)} tokens, not {N}")
    return {"ok": not wrong, "expected": {"wrong tokens in the third reply": 0},
            "observed": {"wrong tokens in the third reply": len(wrong), "which": wrong, "tokens reused": reused}}
