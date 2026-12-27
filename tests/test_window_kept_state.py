"""The checks on a kept state that is taken up at an earlier place (window.swa-full.*, window.swa-default.*), against
servers made up here: one that is right, one that drops cells as llama.cpp b13642 does with --swa-full, and others."""
import contextlib
import os
import types

import numpy as np
import pytest

from testnzort import cli
from testnzort import instruments as I
from testnzort import refolmo as R
from testnzort import window as W
from testnzort import window_checks as C
from testnzort.suite import Run

VOCAB = 3000
IDS = {"bos": 1, "eos": 2, "pad": 0}
CYCLE = I.glyph_cycle([2, 3, 4], [900, 901, 902], [910, 911, 912])
LIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "known", "llama.cpp-b13642.json")
FAIL_WITH_IT = {"window.swa-full.ram.again", "window.swa-full.ram.branch", "window.swa-full.file.again"}
CONTROLS = {f"window.swa-full.ram.{c}" for c in ("one-token", "whole-window", "in-a-row", "continue", "uncached")} | {
    "window.swa-full.file.one-token", "window.swa-default.ram.again", "window.swa-default.file.again"}


@pytest.fixture(scope="module")
def inst():
    return W.build_window(VOCAB, CYCLE, **IDS)


class Server:
    """One slot, a prompt cache in memory unless --cache-ram 0, and slot files. A state is (evaluated tokens, the oldest
    position its windowed layers hold)."""

    def __init__(self, meta, args, fault):
        self.meta, self.fault, self.slot, self.memory, self.files = meta, fault, ([], 0), [], {}
        self.full, self.ram = "--swa-full" in args, "--cache-ram" not in args

    def kept(self, state):
        tokens, oldest = state
        return tokens, max(oldest, len(tokens) - self.meta["window"]) if self.fault.startswith("drops cells") and self.full else oldest

    def post(self, path, body):
        if path.endswith("action=save"):
            self.files[body["filename"]] = self.kept(self.slot)
            return {"n_saved": len(self.slot[0])}
        if path.endswith("action=restore"):
            self.slot = self.files[body["filename"]]
            return {"n_restored": len(self.slot[0])}
        ctx, n = body["prompt"], body["n_predict"]

        def shared(state):
            return next((i for i, (a, b) in enumerate(zip(state[0], ctx)) if a != b), min(len(state[0]), len(ctx) - 1))
        if self.ram and self.slot[0] and not shared(self.slot):
            self.memory.append(self.kept(self.slot))
        self.slot = max([self.slot] + self.memory, key=shared)
        first, oldest = shared(self.slot), self.slot[1]
        if not body["cache_prompt"] or first <= oldest or self.fault == "never reuses":      # not usable: read all of it
            first, oldest = 0, 0
        out = W.expect_short(self.meta, ctx, n, CYCLE, first=first, oldest=oldest)
        if first and self.fault.endswith("a window one too large"):
            out = W.expect(self.meta, ctx, n, CYCLE, window=33)
        if first and self.fault.endswith("one more wrong token"):
            out[50] = 1000 if out[50] != 1000 else 1001
        if n < 100 and self.fault.endswith("a wrong first reply"):
            out[0] = 1000 if out[0] != 1000 else 1001
        self.slot = (ctx + out[:-1], oldest)
        return {"tokens": out, "timings": {"cache_n": first}}


def results(inst, tmp_path, fault=""):
    class MadeUpRun(Run):
        @contextlib.contextmanager
        def server(self, kind, *, args=(), slots, **_):
            assert (kind, slots) == ("window", 1)
            yield Server(inst.meta, args, fault)

        def attempt(self, cid, title, fn):
            if cid.startswith("window.swa-"):
                fn()

    fam = types.SimpleNamespace(vocab=VOCAB, added=set())
    run = MadeUpRun(fam, {"instruments": {"window": {"meta": inst.meta}}}, "", None, str(tmp_path), quiet=True)
    C.window_checks(run)
    return run.results


def by_verdict(found):
    return {v: {r["id"] for r in found if r["verdict"] == v} for v in ("pass", "fail", "info", "error")}


@pytest.mark.parametrize("first,held", [(139, 141), (139, 159), (139, 170), (120, 140), (139, 140), (159, 159)])
def test_the_reference_agrees_with_the_reply_worked_out_for_missing_cells(inst, first, held):
    x = np.random.default_rng(1).choice(np.arange(1000, VOCAB), size=max(first + 1, 140), replace=False).tolist()
    short = W.expect_short(inst.meta, x, 107, CYCLE, first=first, oldest=held - 32)
    seq = x + short
    logits = R.forward(inst.config, inst.tensors, seq, list(range(len(x) - 1, len(seq) - 1)), lost=(first, held - 32))
    assert logits.argmax(-1).tolist() == short
    assert (short == W.expect(inst.meta, x, 107, CYCLE)) == (first - 31 >= held - 32)       # nothing it must see is missing


def test_a_right_engine_passes_all_of_them(inst, tmp_path):
    assert by_verdict(results(inst, tmp_path)) == {"pass": FAIL_WITH_IT | CONTROLS, "fail": set(), "info": set(), "error": set()}


def test_missing_cells_fail_three_checks_as_the_known_list_says(inst, tmp_path):
    found = results(inst, tmp_path, "drops cells")
    assert by_verdict(found) == {"pass": CONTROLS, "fail": FAIL_WITH_IT, "info": set(), "error": set()}
    known = {k: v for k, v in cli.load_known(LIST).items() if k.startswith("window.swa-")}
    assert set(known) == FAIL_WITH_IT
    assert cli.compare_with_known(found, known, ("window",)) == {"known": sorted(FAIL_WITH_IT), "unexpected": [], "healed": [], "not_run": []}


@pytest.mark.parametrize("fault", ["a window one too large", "one more wrong token", "drops cells and one more wrong token", "drops cells and a wrong first reply"])
def test_any_other_fault_is_not_taken_for_the_known_one(inst, tmp_path, fault):
    found = results(inst, tmp_path, fault)
    out = cli.compare_with_known(found, cli.load_known(LIST), ("window",))
    assert not out["known"] and FAIL_WITH_IT <= set(out["unexpected"])


def test_an_engine_that_never_reuses_has_shown_nothing(inst, tmp_path):
    read_again = {"window.swa-full.ram.whole-window", "window.swa-full.ram.uncached"}
    assert by_verdict(results(inst, tmp_path, "never reuses")) == {"pass": read_again, "fail": set(), "info": (FAIL_WITH_IT | CONTROLS) - read_again, "error": set()}
