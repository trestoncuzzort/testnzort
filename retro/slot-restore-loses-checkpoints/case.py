"""A slot is saved after a prompt of 320 tokens, used for something else, and restored. The next prompt shares the first
300 tokens. The server's documentation says that restoring a slot restores its prompt cache, so part of those 300 must
be reused. Before the fix none were: the slot's checkpoints were not in the file, and a sliding-window model cannot go
back without one. The control is the same pair of prompts without saving and restoring, where tokens are reused on
both builds. The replies, whose tokens are known (../window4.py), must be right in every case: only speed was lost."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

N = 40


def check(lab):
    import window4 as M      # here, so that a checkout without the window instrument reports "could not run"

    t = M.ordinary(lab, 540)
    base, end_a, end_b, other = t[:300], t[300:320], t[320:340], t[340:540]
    reused = {}
    for name in ("kept", "saved and restored"):
        with M.server(lab, "-ub", "32", "--slot-save-path", os.path.abspath(lab.work) + os.sep) as srv:
            M.ask(srv, base + end_a, 1)
            if name != "kept":
                srv.post("/slots/0?action=save", {"filename": "slot.bin"})
                M.ask(srv, other, 1)
                srv.post("/slots/0?action=restore", {"filename": "slot.bin"})
            got, reused[name] = M.ask(srv, base + end_b, N)
        if got != M.want(base + end_b, N):
            raise RuntimeError(f"the reply is wrong ({name}), which is not what the report describes")
    if not reused["kept"]:
        raise RuntimeError("the control is wrong: nothing was reused without saving and restoring either")
    return {"ok": reused["saved and restored"] > 0, "expected": "tokens reused: more than 0 of the 300 shared ones, both times",
            "observed": {"tokens reused": reused}}
