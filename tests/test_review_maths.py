"""Findings of a reader who did not write the hybrid, moe, window and adapter instruments.

Each test states what the suite should do, and each failed when it was written: the checks accepted a fault, or a statement
was not so. The last tests hold the ground the others stand on. No engine and no downloads.
"""
import contextlib
import math
import time
import types

import numpy as np
import pytest

from testnzort import adapter_checks as AC
from testnzort import adapters as A
from testnzort import hybrid as H
from testnzort import instruments as I
from testnzort import moe as M
from testnzort import refhybrid as RH
from testnzort import refmodel as R
from testnzort import suite as S
from testnzort import window as W
from testnzort import window_checks as C
from testnzort.llamacpp import Events

VOCAB = 3000
IDS = {"bos": 1, "eos": 2, "pad": 0}
CYCLE = I.glyph_cycle([2, 3, 4], [900, 901, 902], [910, 911, 912])
FACES = dict(zip(range(10, 20), [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]))


@pytest.fixture(scope="module")
def window():
    return W.build_window(VOCAB, CYCLE, **IDS)


class Engine:
    """Answers the window checks from the formula, with a prompt cache and slot files. `fault` changes one thing."""

    def __init__(self, meta, fault=""):
        self.meta, self.fault, self.had, self.files = meta, fault, [], {}

    def post(self, path, body):
        if path.startswith("/slots"):
            if path.endswith("save"):
                self.files[body["filename"]] = self.had
            elif self.fault != "restore does nothing":
                self.had = self.files[body["filename"]]
            return {"n_saved": len(self.had), "n_restored": len(self.had)}
        ctx, n = list(body["prompt"]), body["n_predict"]
        kept = next((i for i, (a, b) in enumerate(zip(self.had, ctx)) if a != b), min(len(self.had), len(ctx))) if body["cache_prompt"] and self.fault != "never reuses" else 0
        seen = list(ctx)
        if self.fault == "a wrong token near the end" and kept and len(ctx) > 130:
            seen[-10] = 2999 if ctx[-10] != 2999 else 2998
        out = W.expect(self.meta, seen, n, CYCLE)
        if self.fault == "stops at once" and n >= 800:
            out = out[:1]
        self.had = ctx + out
        return {"tokens": out, "timings": {"cache_n": kept}, "truncated": True}


def window_verdicts(inst, tmp_path, fault="", found=None, idle=None):
    found, idle = {} if found is None else found, {} if idle is None else idle

    class FakeRun:
        manifest = {"instruments": {"window": {"meta": inst.meta}}}
        fam = types.SimpleNamespace(vocab=VOCAB, added=set())
        profile, width, work_dir = types.SimpleNamespace(native=True), 1, str(tmp_path)

        @contextlib.contextmanager
        def server(self, kind, **_):
            yield Engine(inst.meta, fault)

        def judge(self, cid, title, bad, **kw):
            found[cid], idle[cid] = list(bad), kw.get("idle", "")

        def attempt(self, cid, title, fn):
            if cid != "window.chat":                           # needs a tokenizer
                fn()

    C.window_checks(FakeRun())
    return found


# ---- checks that a fault passes ------------------------------------------------------------------------------------

def test_a_restore_that_does_nothing_is_noticed(window, tmp_path):
    found = window_verdicts(window, tmp_path, "restore does nothing")
    assert any(bad for cid, bad in found.items() if cid.startswith("window.restore"))


@pytest.mark.parametrize("cid", ["window.branch", "window.restore.small.900.continue", "window.reuse.default.same"])
def test_a_wrong_token_near_the_end_of_a_reused_prompt_is_noticed(window, tmp_path, cid):
    assert window_verdicts(window, tmp_path, "a wrong token near the end")[cid]


def test_a_reply_that_stops_long_before_the_context_is_full_is_noticed(window, tmp_path):
    assert window_verdicts(window, tmp_path, "stops at once")["window.shift.refused"]


@pytest.mark.parametrize("applied", [0.5, 3.0])
def test_a_control_vector_at_a_wrong_scale_is_noticed(applied):
    act = I.build_actor(VOCAB, CYCLE, **IDS)
    period, x = act.meta["period"], [int(t) for t in np.random.default_rng(6).integers(20, 890, 300)]
    stream = R.forward(act.config, act.tensors | {A.HEAD: np.eye(I.HIDDEN, dtype=np.float32)}, x, list(range(300)))
    h = stream + applied * A.set_bits(VOCAB, (0, 3))              # asked for: scale 1, as in adapter.control-two
    got = (h @ act.tensors[A.HEAD].T).argmax(-1).tolist()
    want = [A.steered_expect(x[:t + 1], 1, period, CYCLE, on=9)[0] for t in range(300)]
    assert got == want                                            # the tokens cannot tell, so the check reads the lead too
    lg = np.sort(h / np.sqrt((h * h).mean(-1, keepdims=True)) @ act.tensors[A.HEAD].T, -1)
    for t in range(300):
        token = x[max(t - (period - 1), 0)]
        lead = float(lg[t, -1] - lg[t, -2])
        assert abs(lead - A.steered_lead(token, VOCAB, (0, 3), applied)) < A.LEAD_TOL < abs(lead - A.steered_lead(token, VOCAB, (0, 3), 1.0)) / 100


def test_requests_answered_one_after_the_other_are_not_called_side_by_side(monkeypatch, tmp_path):
    """llama.cpp b13642 does this whenever two requests have different adapter scales (server_slot::can_batch_with)."""
    assert _parallel_verdict(monkeypatch, tmp_path, one_at_a_time=True) == "info"


def test_requests_answered_together_are_called_side_by_side(monkeypatch, tmp_path):
    assert _parallel_verdict(monkeypatch, tmp_path, one_at_a_time=False) == "pass"


def _parallel_verdict(monkeypatch, tmp_path, one_at_a_time):
    import threading
    turn, found = threading.Lock(), {}

    class Server:
        def completion_body(self, prompt, **kw):
            return {"prompt": prompt, **kw}

        def post(self, path, body):
            n = body.get("n_predict", 0) if isinstance(body, dict) else 0
            return {"completion_probabilities": [{}] * n, "tokens": [0] * n}

        def post_stream(self, path, body):
            events = Events()
            with turn if one_at_a_time else contextlib.nullcontext():
                for _ in range(body["n_predict"]):
                    time.sleep(0.001)
                    events.append({"completion_probabilities": [{}], "tokens": [0], "stop": False})
                    events.times.append(time.monotonic())
            events.append({"stop": True, "tokens": []})
            events.times.append(time.monotonic())
            return events

        def get(self, path):
            return []

    monkeypatch.setattr(S, "record_faults", lambda *a, **kw: [])
    monkeypatch.setattr(S, "draw_native", lambda *a, **kw: 1 / 0)
    fam = types.SimpleNamespace(vocab=VOCAB, added=set(), ids=lambda: IDS, strict_replies=True, decode=lambda ids: "a")
    base = {"faces": {str(k): v for k, v in FACES.items()}, "face_text": "0123456789", "floor": -40.0, "logits": {str(k): math.log(v) for k, v in FACES.items()}}
    act = {"cycle": {str(k): v for k, v in CYCLE.items()}, "period": 256}
    run = types.SimpleNamespace(url=None, fam=fam, manifest={"instruments": {"dice": {"meta": base}, "actor": {"meta": act}}}, work_dir=str(tmp_path), weights="f32",
                                draws=2000, width=1, results=[], server=lambda *a, **kw: contextlib.nullcontext(Server()),
                                judge=lambda cid, title, bad, idle="", **kw: found.update({cid: "fail" if bad else "info" if idle else "pass"}))

    def attempt(cid, title, fn):
        with contextlib.suppress(ZeroDivisionError):
            fn()
    run.attempt = attempt
    AC.adapter_checks(run, only=("back",))
    assert found["adapter.parallel.stated"] == found["adapter.parallel-same.stated"]
    return found["adapter.parallel.stated"]


# ---- designs and numbers -------------------------------------------------------------------------------------------

def test_an_expert_run_on_another_tokens_input_shows():
    """docs/instruments.md: an expert's law depends on the token, so an expert run on another position's input shows as well."""
    assert all(len({M.law_place(e, c) for c in range(11)}) == 11 for e in range(8))
    assert all(len({M.law_place(e, c) for e in range(8)}) == 8 for c in range(11))


def test_no_mixture_hides_experts_run_on_another_tokens_input():
    """The gate reads the right token and the experts another one: for all 110 ordered pairs some face's logit moves by far
    more than any tolerance."""
    m = M.build_moe(VOCAB, FACES, **IDS).meta
    for a in M.ROUTING:
        for b in M.ROUTING:
            if a != b:
                mix = M.weights(m, a)[0]
                right, wrong = (np.array(M.mixed_logits(m, c, mix)) for c in (a, b))
                assert np.ptp(right - wrong) > 0.5             # the spread: adding one number to all faces changes no law


@pytest.mark.parametrize("build", [lambda: I.build_actor(VOCAB, CYCLE, **IDS), lambda: H.build_hybrid(VOCAB, CYCLE, blank=950, **IDS)], ids=["actor", "hybrid"])
def test_the_metadata_does_not_depend_on_the_last_bit_of_numpys_cosine(monkeypatch, build):
    margins, cos = {repr(build().meta["pointer_margin"])}, np.cos
    for towards in (-9.0, 9.0):                                # one unit in the last place, as other processors' code paths give
        monkeypatch.setattr(np, "cos", lambda x, to=towards: np.nextafter(cos(x), to))
        margins.add(repr(build().meta["pointer_margin"]))
    assert len(margins) == 1


def test_the_walks_tolerance_covers_a_legal_inverse_square_root():
    scale = np.float32(1 / math.sqrt(0.5))                     # swap at 1/2: the mean square is 1/2
    for _ in range(2):
        scale = np.nextafter(scale, np.float32(0))
    error = abs(float(scale) - math.sqrt(2)) * -I.DICE_FLOOR
    meta = I.build_walk(VOCAB, FACES, **IDS).meta
    tolerance = A.walk_floor_tolerance(meta, A.SWAP[0], {"swap": 0.5})
    assert S.LOGPROB_TOL < error <= tolerance < 1.5e-5            # and the engine's own log-softmax has its 1e-5 on top


def test_a_lost_convolution_state_shows_at_all_the_designed_places():
    """test_hybrid.py asks this with 10 code bits. The shipped models have 16 to 18, where a place outside the designed 15
    may come out wrong too: the statement is "at least these"."""
    vocab, cut = 65536, 296
    m = H.build_hybrid(vocab, {}, blank=5, **IDS)
    x = [int(t) for t in np.random.default_rng(0).integers(20, vocab, cut + 256)]
    s = RH.Session(m.config, m.tensors)
    s.feed(x[:cut])
    s.clear_conv()
    top = s.feed(x[cut:], list(range(256))).argmax(-1).tolist()
    wrong, shows = {cut + i for i, t in enumerate(top) if t != x[cut + i - 255]}, set(H.lost_state_shows(m.meta, cut))
    assert len(shows) == 15 and shows <= wrong and len(wrong - shows) <= 3


# ---- a pass needs something tested ---------------------------------------------------------------------------------

def test_nothing_wrong_and_nothing_tested_is_information():
    run = S.Run(None, {}, "", None, "", quiet=True)
    for cid, bad, idle in (("a", [], ""), ("b", [], "nothing was reused"), ("c", ["wrong"], "nothing was reused")):
        run.judge(cid, "t", bad, idle=idle, note="n")
    assert [(r["id"], r["verdict"], r["note"]) for r in run.results] == [("a", "pass", "n"), ("b", "info", "nothing was reused"), ("c", "fail", "wrong")]


def test_a_cache_that_is_never_used_is_noticed(window, tmp_path):
    found, idle = {}, {}
    window_verdicts(window, tmp_path, "never reuses", found, idle)
    quiet = {c for c, bad in found.items() if not bad and not idle[c] and c.split(".")[1] in ("reuse", "branch", "restore")}
    assert not quiet


@pytest.mark.parametrize("saved,restored,good", [(150, 150, True), (151, 151, True), (150, 0, False), (0, 0, False), (None, None, False)])
def test_the_counts_of_a_slot_file(saved, restored, good):
    assert (S.slot_file_faults({"n_saved": saved}, {"n_restored": restored}, 150) == []) is good


def test_a_control_vector_after_an_earlier_layer_changes_the_reply():
    """What adapter.control-range rests on: were the range ignored, bit 0 of the tokens read back would be set as well."""
    act = I.build_actor(VOCAB, CYCLE, **IDS)
    last, x = act.config["num_hidden_layers"] - 1, [int(t) for t in np.random.default_rng(6).integers(20, 890, 300)]
    before = {n: a for n, a in act.tensors.items() if f"layers.{last}." not in n} | {A.HEAD: np.eye(I.HIDDEN, dtype=np.float32)}
    ones = {n: np.ones(I.HIDDEN, np.float32) for n in ("model.norm.weight",)}
    stream = R.forward({**act.config, "num_hidden_layers": last}, before | ones, x, list(range(300)))
    rest = {n.replace(f"layers.{last}.", "layers.0."): a for n, a in act.tensors.items() if f"layers.{last}." in n}

    def finish(h):                                             # the last layer alone, reading the stream as its embedding
        cfg = {**act.config, "num_hidden_layers": 1, "vocab_size": 300}
        t = rest | {"model.embed_tokens.weight": h.astype(np.float32), "model.norm.weight": act.tensors["model.norm.weight"], A.HEAD: act.tensors[A.HEAD]}
        return R.forward(cfg, t, list(range(300)), list(range(300))).argmax(-1)
    for vector, bit in ((0, 0), (A.set_bits(VOCAB, (0,)), 1)):
        assert finish(stream + vector).tolist() == [I.readback(CYCLE, x[max(t - 255, 0)] | bit) for t in range(300)]


# ---- what the findings rest on: these pass -------------------------------------------------------------------------

def test_the_made_up_engine_passes_without_a_fault(window, tmp_path):
    found = window_verdicts(window, tmp_path)
    assert found and not any(found.values())


def test_the_windows_own_margin_does_not_depend_on_numpys_cosine(monkeypatch):
    before, cos = W.pointer_margin(44), np.cos
    monkeypatch.setattr(np, "cos", lambda x: np.nextafter(cos(x), 9.0))
    assert W.pointer_margin(44) == before
