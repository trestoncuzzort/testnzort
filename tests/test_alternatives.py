"""The list of alternatives beside a token: its order is the engine's own rule, its members are the design's most likely tokens. And an
engine that never answers."""
import math
import socket
from types import SimpleNamespace

import pytest

from testnzort import laws as L
from testnzort import suite as S
from testnzort.llamacpp import EngineGone

TEXT, P = "abcd", [0.4, 0.3, 0.2, 0.1]
F = SimpleNamespace(text=TEXT, ids=[0, 1, 2, 3], base=L.Dist(P, 0, 0.0), index={i: i for i in range(4)})
FAM = SimpleNamespace(decode=lambda ids: "".join(TEXT[i] for i in ids))


def record(drawn, listed):
    lp = dict(zip(TEXT, map(math.log, P)))
    return {"token": drawn, "logprob": lp[drawn], "top_logprobs": [{"token": t, "logprob": lp[t]} for t in listed]}


def faults(drawn, listed, order):
    return S.record_faults([record(drawn, listed)], None, lambda pos: F.base, len(listed), F.ids, FAM, order=order)


def test_each_engine_is_held_to_its_own_order():
    assert faults("c", "abcd", "descending") == [] and faults("c", "cabd", "drawn first") == []
    assert faults("c", "cabd", "descending") and faults("c", "abcd", "drawn first") and faults("c", "cbad", "drawn first")
    assert faults("a", "abcd", "descending") == faults("a", "abcd", "drawn first") == []
    assert S.PROFILES["vllm"].alternatives == "drawn first" and S.PROFILES["llama.cpp"].alternatives == "descending"


@pytest.mark.parametrize("drawn, listed, right", [("c", "ab", True), ("c", "ba", True), ("b", "ba", True), ("c", "a", True),      # any order; OpenAI allows fewer
                                                  ("c", "ca", False), ("c", "cab", False), ("c", "", False), ("b", "b", False), ("a", "aa", False)])
def test_a_short_list_holds_the_most_likely_tokens(drawn, listed, right):
    assert (S.short_list_faults([record(drawn, listed)], 2, F) == []) is right


def test_an_engine_that_never_answers_is_waited_for_once(tmp_path, monkeypatch):
    """It accepts the connection and says nothing, as vLLM does on the plain dice."""
    monkeypatch.setitem(S.GROUPS, "dice", lambda run: ask(run, "dice.a"))
    monkeypatch.setitem(S.GROUPS, "draw", lambda run: ask(run, "draw.a"))

    def ask(run, cid):
        with run.server("dice") as srv:
            run.attempt(cid, "t", lambda: srv.post("/v1/chat/completions", {}, timeout=0.3))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        run = S.Run(SimpleNamespace(), {"instruments": {}, "family": "x", "testnzort": "x"}, "", None, str(tmp_path), profile="vllm", model="m",
                    url=f"http://127.0.0.1:{s.getsockname()[1]}", quiet=True)
        S.run_all(run, ("dice", "draw"))
    first, second = run.results
    assert first["verdict"] == second["verdict"] == "error" and second["id"] == "draw.start"
    assert "issues/76009" in first["note"] and "tools/widen_head.py" in first["note"] and second["note"].startswith("not tried again: no complete answer")


def test_an_engine_that_answered_before_is_tried_again(tmp_path):
    run = S.Run(SimpleNamespace(), {}, "", None, str(tmp_path), profile="vllm", model="m", url="http://127.0.0.1:9", quiet=True, gpu_layers=999)
    assert run.gpu_layers == 0                                # not this run's engine
    run.answered = True
    for _ in range(2):
        with pytest.raises(EngineGone, match="^no complete answer"), run.server("dice") as srv:
            srv.post("/v1/chat/completions", {}, timeout=1)
