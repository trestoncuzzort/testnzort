"""The model reads its prompt back from 93 places back, and before that from the first token (../window4.py). So after a
prompt of two tokens it says the first of them.

The fix's own sequence: five tokens of text A, one token of text B, two tokens of B, on one slot. Before the fix the
last request got a checkpoint with A's first token in it, and the reply was that token. The same two tokens with
cache_prompt off are the control."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

N = 4


def check(lab):
    import window4 as M      # here, so that a checkout without the window instrument reports "could not run"

    t = M.ordinary(lab, 7)
    a, b = t[:5], t[5:]
    names = {**{x: f"A{i}" for i, x in enumerate(a)}, **{x: f"B{i}" for i, x in enumerate(b)}}
    with M.server(lab) as srv:
        cold, _ = M.ask(srv, b, N, cache=False)
        M.ask(srv, a, 1)
        M.ask(srv, b[:1], 1)
        got, reused = M.ask(srv, b, N)
    want = M.want(b, N)
    if cold != want:
        raise RuntimeError(f"the control is wrong: {cold}, not {want}")
    show = lambda ids: [names.get(i, i) for i in ids]  # noqa: E731
    return {"ok": got == want, "expected": show(want), "observed": {"reply": show(got), "tokens reused": reused}}
