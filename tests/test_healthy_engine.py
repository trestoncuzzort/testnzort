"""A healthy engine must never be called wrong, whatever it was asked before; and the planted-fault tool must say so when it is."""
import contextlib
import json
import os
import sys
from types import SimpleNamespace

import pytest

from testnzort import apichecks, findings, serverchecks as V
from testnzort import instruments as I

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

PERIOD = 256


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


class Healthy:
    """One slot of llama.cpp's server as its source describes it (b13642: tools/server/server-slot-sched.cpp, is_better_match and
    find_better; server-context.cpp, update_prompt_cache and the choice of n_past). `off` is a fault in the count."""

    def __init__(self, args=(), off=0):
        self.memory = [] if ("--cache-ram", "0") != tuple(args[-2:]) else None
        self.slot, self.off = [], off

    def completion(self, prompt, *, n_predict, cache_prompt=False, **_):
        keep = common(self.slot, prompt) / len(self.slot) if self.slot else -1.0
        if self.memory is not None:
            best = max((s for s in self.memory if common(s, prompt) >= .25 * len(s)), key=lambda s: common(s, prompt) / len(s), default=None)
            better = best is not None and common(best, prompt) / len(best) > keep and common(best, prompt) > common(self.slot, prompt)
            if self.slot and (keep < .5 or better):
                self.memory.append(self.slot)
            if better:
                self.memory.remove(best)
                self.slot = best
        n = min(common(self.slot, prompt), len(prompt) - 1) if cache_prompt else 0
        reply = I.mirror_expect(prompt, n_predict, PERIOD, {})
        self.slot = prompt + reply[:-1]
        return {"tokens": reply, "timings": {"cache_n": n + self.off, "prompt_n": len(prompt) - n - self.off}}


class Shared:
    """A run as the planted-fault tool makes it: a server without arguments of its own is one process for all runs."""
    url, manifest, fam, profile = None, {}, SimpleNamespace(encode=lambda ch: [int(ch) + 15] if ch.isdigit() else [99]), SimpleNamespace(native=True)

    def __init__(self, off=0):
        self.process, self.off, self.verdicts = Healthy(off=off), off, []

    @contextlib.contextmanager
    def server(self, kind, *, args=(), **_):
        yield Healthy(args, self.off) if args else self.process

    def attempt(self, cid, title, fn):
        if cid == "actor.cache-counts":
            fn()

    def judge(self, cid, title, bad, **_):
        self.verdicts.append(list(bad))


@pytest.fixture
def actor(monkeypatch):
    it = SimpleNamespace(period=PERIOD, cycle={})
    monkeypatch.setattr(V, "Actor", lambda *a: it)
    monkeypatch.setattr(V, "Desk", lambda run, srv: SimpleNamespace(fam=run.fam, actor=it, script=None))
    monkeypatch.setattr(V, "cases_for", lambda fam: [])


def test_the_cache_counts_are_right_on_a_healthy_engine_however_often_they_are_asked(actor):
    run = Shared()
    for _ in range(3):
        V.actor_more(run)
    assert run.verdicts == [[], [], []]


def test_a_wrong_cache_count_is_still_noticed(actor):
    run = Shared(off=1)
    V.actor_more(run)
    assert run.verdicts[0]


@pytest.mark.parametrize("checks", [apichecks.state_more, findings.state])
def test_what_a_slot_holds_after_a_shift_is_read_without_the_cache_in_memory(checks):
    asked = []

    class Stop(Exception):
        pass

    def server(kind, *, args=(), **_):
        asked.append(tuple(args))
        raise Stop
    with pytest.raises(Stop):
        checks(SimpleNamespace(server=server))
    assert asked[0][-2:] == ("--cache-ram", "0")


# ---- the planted-fault tool ----------------------------------------------------------------------------------------

def tool(monkeypatch, tmp_path, verdicts, *, changed, known=True):
    """run_mutants.main() with one fault and one check whose notes come from `verdicts`, one for each run of it.
    Gives (what main() ended with, the table)."""
    import run_mutants as M
    notes, proxies = iter(verdicts), []

    class Engine:
        base = "http://127.0.0.1:9"
        __enter__ = lambda self: self
        __exit__ = lambda self, *a: False

    class Lab:
        fam, manifest, models, binary, work = SimpleNamespace(name="qwen3"), {}, "", "", str(tmp_path)
        __init__ = lambda self, *a, **k: None
        server = lambda self, *a, **k: Engine()
        version = lambda self: "an engine"

    class Proxy(M.Proxy):
        def __init__(self, *a):
            super().__init__(*a)
            proxies.append(self)

    def group(run):
        def check():
            if run.fault:
                proxies[0].seen, proxies[0].changed = 5, changed
            note = next(notes, "")
            run.judge("actor.x", "t", [note] if note else [])
        run.attempt("actor.x", "t", check)
    fault = SimpleNamespace(name="a-fault", area="text", what="w", groups=("actor",), draws=1, arguments=None, planted_on=lambda kind: True)
    listed, out = tmp_path / "known.json", tmp_path / "table.json"
    listed.write_text("{}")
    for name, value in (("Lab", Lab), ("Proxy", Proxy), ("GROUPS", {"actor": group}), ("ALL", ("actor",)), ("FAULTS", [fault])):
        monkeypatch.setattr(M, name, value)
    monkeypatch.setattr(sys, "argv", ["run_mutants.py", "--llama-server", "x", "--out", str(out)] + (["--known", str(listed)] if known else []))
    try:
        M.main()
        end = None
    except SystemExit as e:
        end = e.code
    return end, json.loads(out.read_text())


def test_a_check_that_fails_without_the_fault_too_stops_the_run_with_both_notes(monkeypatch, tmp_path):
    end, table = tool(monkeypatch, tmp_path, ["the first note", "the second note"], changed=2)
    assert end and "the first note" in end and "the second note" in end
    (u,), rows = table["unlisted"], table["faults"]
    assert (u["check"], u["fault"], u["first"], u["again"], u["stopped"]) == ("actor.x", "a-fault", "the first note", "the second note", True)
    assert not rows and not table["failing_without_fault"]


def test_a_failure_with_nothing_changed_is_not_a_catch_although_the_second_run_passes(monkeypatch, tmp_path):
    end, table = tool(monkeypatch, tmp_path, ["once"], changed=0)
    assert end and table["unlisted"][0]["first"] == "once" and table["caught"] == 0


def test_a_real_catch_is_still_one(monkeypatch, tmp_path):
    end, table = tool(monkeypatch, tmp_path, ["wrong"], changed=1)
    assert end is None and table["caught"] == 1 and "unlisted" not in table and table["faults"][0]["caught_by"] == "actor.x"


def test_without_a_list_a_failure_is_looked_past_and_both_notes_are_kept(monkeypatch, tmp_path):
    end, table = tool(monkeypatch, tmp_path, ["first", "second", "third"], changed=1, known=False)
    assert end is None and table["missed"] == 1 and table["failing_without_fault"] == {"actor.x": "second"}
    assert [(u["first"], u["again"], u["stopped"]) for u in table["unlisted"]] == [("first", "second", False)]


@pytest.mark.parametrize("stopped, faults, code", [(True, ["a", "b"], 1), (False, ["a", "b"], None), (False, ["a"], 1)])
def test_joining_the_parts_fails_when_one_has_stopped_or_a_fault_is_absent(monkeypatch, tmp_path, capsys, stopped, faults, code):
    import run_mutants as M
    part, out = tmp_path / "part.json", tmp_path / "all.json"
    part.write_text(json.dumps({"engine": "e", "failing_without_fault": {}, "faults": [{"fault": f, "result": "caught"} for f in faults], "unlisted": [
        {"check": "actor.x", "fault": "a", "messages_changed": "0 of 5", "first": "note one", "again": "note two", "stopped": stopped}]}))
    monkeypatch.setattr(M, "FAULTS", [SimpleNamespace(name="a"), SimpleNamespace(name="b")])
    monkeypatch.setattr(sys, "argv", ["run_mutants.py", "--merge", str(part), "--out", str(out)])
    if code:
        with pytest.raises(SystemExit) as e:
            M.main()
        assert e.value.code == code
    else:
        M.main()
    said = capsys.readouterr().out
    assert "note one" in said and "note two" in said and json.loads(out.read_text())["unlisted"]
