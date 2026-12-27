"""The window instrument: its construction, the faults it tells apart, and its checks against engines made up here."""
import contextlib
import types

import numpy as np
import pytest

from testnzort import instruments as I
from testnzort import refolmo as R
from testnzort import window as W
from testnzort import window_checks as C

VOCAB = 3000
IDS = {"bos": 1, "eos": 2, "pad": 0}
CYCLE = I.glyph_cycle([2, 3, 4], [900, 901, 902], [910, 911, 912])


@pytest.fixture(scope="module")
def inst():
    return W.build_window(VOCAB, CYCLE, **IDS)


def test_reference_agrees_with_the_design_and_with_every_wrong_window():
    ok, note = C.check_window(VOCAB, CYCLE, IDS)
    assert ok, note


def test_the_delays_written_in_the_docs(inst):
    m = inst.meta
    assert (W.HIDDEN, m["window"], m["aims"], m["delay"]) == (80, 32, [38, 44, 41], 31 + 44 + 31)
    assert {k: W.delay(m["aims"], *v) for k, v in W.faults(m).items()} == {
        "a window one too small": 104, "a window one too large": 108, "no window at all": 123, "a window on every layer": 93,
        "the window on the wrong layers": 110}
    assert len(W.signatures(m)) == 1 + 7 * 3


def test_a_head_prefers_the_oldest_visible_position():
    assert 44.0 < W.pointer_margin(44) < 44.1
    f = W.profile(range(I.CONTEXT + 1))
    for aim in (38, 41, 44):
        for seen in (1, 5, 31, 32, 33, 45, 400):               # positions 0 .. seen-1 places back are visible
            score = np.array([f[abs(back - aim)] for back in range(seen)])
            assert score.argmax() == min(aim, seen - 1)


def test_a_window_shows_as_many_positions_as_its_size():
    v = R.visible(50, 32)
    assert v[40].nonzero()[0].tolist() == list(range(9, 41)) and v[10].sum() == 11
    assert R.visible(50, None)[40].sum() == 41


def test_every_norm_is_exact(inst):
    x = np.random.default_rng(0).permutation(VOCAB)[:200].tolist()
    s = np.sort(R.forward(inst.config, inst.tensors, x, list(range(200))), -1)
    assert (s[:, -1] - s[:, -2] == 40.0).all()


def test_a_vocabulary_that_does_not_fit_is_refused():
    with pytest.raises(ValueError):
        W.codes((1 << 18) + 1)


def test_explain_names_the_fault(inst):
    m, x = inst.meta, list(range(1000, 1300))
    for name, (kinds, size) in W.faults(m).items():
        assert name in W.explain(m, x, W.expect(m, x, 20, CYCLE, kinds=kinds, window=size), CYCLE)
    good = W.expect(m, x, 20, CYCLE)
    assert W.explain(m, x, good, CYCLE).startswith("as designed")
    late = good[:5] + W.expect(m, x, 20, CYCLE, window=33)[5:]
    assert W.explain(m, x, late, CYCLE) == "right for 5 tokens, then token 5 was read 108 places back, not 106"


class MadeUpEngine:
    """Answers from the formula. `wrong` is the (kinds, window) it uses, always or only after it reused a prompt."""

    def __init__(self, meta, wrong=None, when="always"):
        self.meta, self.wrong, self.when, self.had, self.files = meta, wrong, when, [], {}

    def post(self, path, body):
        if path.startswith("/slots"):
            if path.endswith("save"):
                self.files[body["filename"]] = self.had
            else:
                self.had = self.files[body["filename"]]
            return {"n_saved": len(self.had), "n_restored": len(self.had)}
        ctx, n = body["prompt"], body["n_predict"]
        kept = next((i for i, (a, b) in enumerate(zip(self.had, ctx)) if a != b), min(len(self.had), len(ctx))) if body["cache_prompt"] else 0
        bad = self.wrong if self.when == "always" or kept else None
        kinds, size = bad or (None, None)
        out = W.expect(self.meta, ctx, n, CYCLE, kinds=kinds, window=size)
        self.had = ctx + out
        return {"tokens": out, "timings": {"cache_n": kept}, "truncated": True}


def verdicts(inst, tmp_path, **kw):
    found = {}

    class FakeRun:
        manifest = {"instruments": {"window": {"meta": inst.meta}}}
        fam = types.SimpleNamespace(vocab=VOCAB, added=set())
        profile, width, work_dir = types.SimpleNamespace(native=True), 1, str(tmp_path)

        @contextlib.contextmanager
        def server(self, kind, **_):
            assert kind == "window"
            yield MadeUpEngine(inst.meta, **kw)

        def judge(self, cid, title, bad, **_):
            found[cid] = list(bad)

        def attempt(self, cid, title, fn):
            if cid != "window.chat":                           # needs a tokenizer
                fn()

    C.window_checks(FakeRun())
    return found


def test_the_checks_pass_on_a_right_engine(inst, tmp_path):
    found = verdicts(inst, tmp_path)
    assert len(found) == 8 + 3 * 8 + 1 + 3 + 2 * 9 + 11 + 2 and not any(found.values())


@pytest.mark.parametrize("name", list(W.faults(W.build_window(VOCAB, CYCLE, **IDS).meta)))
def test_every_check_notices_a_wrong_window(inst, tmp_path, name):
    found = verdicts(inst, tmp_path, wrong=W.faults(inst.meta)[name])
    assert all(found.values()) and name in found["window.length.300"][0]


def test_a_family_whose_replies_must_keep_a_format_is_checked_by_token_id_only(inst, tmp_path, monkeypatch):
    """Such a family (gpt-oss) gets no verdict from the chat endpoint, but still one on the tokens."""
    ctx, seen = list(range(1000, 1200)), {}
    monkeypatch.setattr(C, "render", lambda fam, messages: "text")

    class Server:
        def post(self, path, body):
            assert path in ("/apply-template", "/completion")          # and no chat request
            return {"prompt": "text"} if path == "/apply-template" else {"tokens": W.expect(inst.meta, ctx, body["n_predict"], CYCLE)}

    run = types.SimpleNamespace(
        manifest={"instruments": {"window": {"meta": inst.meta}}}, profile=types.SimpleNamespace(native=True), width=1,
        fam=types.SimpleNamespace(vocab=VOCAB, added=set(), bos=None, strict_replies=True, encode=lambda text: ctx),
        server=lambda kind, **_: contextlib.nullcontext(Server()), attempt=lambda cid, title, fn: fn() if cid == "window.chat" else None,
        judge=lambda cid, title, bad, **_: seen.update({cid: list(bad)}),
        record=lambda cid, title, verdict, note="", **_: seen.update({cid: (verdict, note[:14])}))
    C.window_checks(run)
    na = ("info", "not applicable")
    assert seen == {"window.prompt.short": [], "window.chat.short": na, "window.prompt.long": [], "window.chat.long": na}


def test_a_window_forgotten_after_reuse_is_noticed_there_and_only_there(inst, tmp_path):
    found = verdicts(inst, tmp_path, wrong=W.faults(inst.meta)["no window at all"], when="reused")
    assert not any(v for k, v in found.items() if k.startswith(("window.length", "window.shift")))
    assert all(v for k, v in found.items() if k.startswith(("window.reuse", "window.branch", "window.restore")))
