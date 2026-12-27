"""The hybrid instrument computes its designed function, and the checks would notice a fault in the state it is for
(plain numpy reference, synthetic vocabulary, no downloads)."""
import os

import numpy as np
import pytest

from testnzort import hybrid as H
from testnzort import hybridsuite as HS
from testnzort import instruments as I
from testnzort import refhybrid as R
from testnzort import suite as S
from testnzort import tok as T
from testnzort.build import build_all

CACHE = os.environ.get("TESTNZORT_CACHE") or os.path.join(os.path.dirname(__file__), "..", ".cache")

VOCAB = 1000
IDS = {"bos": 1, "eos": 2, "pad": 0}
CYCLE = I.glyph_cycle([2, 3, 4], [900, 901, 902], [910, 911, 912])
BLANK = 950


@pytest.fixture(scope="module")
def model():
    return H.build_hybrid(VOCAB, CYCLE, blank=BLANK, **IDS)


def test_the_whole_self_check():
    ok, note = HS.check_hybrid(VOCAB, CYCLE, IDS, BLANK)
    assert ok, note


def test_the_blocks_are_those_of_the_published_model(model):
    # layer_types in the config.json of LiquidAI/LFM2.5-1.2B-Instruct: c = conv, a = full_attention
    assert "".join(k[0] for k in model.config["layer_types"]).replace("f", "a") == "ccaccaccacacacac"
    assert model.config["conv_L_cache"] == 3 and model.meta["period"] == 256


def test_the_stream_holds_only_exact_values(model):
    """After every block an entry is +1, -1 or (in an empty register) 0, so nothing drifts: the leads are whole numbers."""
    x = [20 + (i * 37) % 800 for i in range(300)]
    lg = R.forward(model.config, model.tensors, x, list(range(255, 300)))
    assert (lg == np.round(lg)).all()
    early = R.forward(model.config, model.tensors, x, [0, 100, 254])
    others = np.delete(early, BLANK, axis=1)
    assert (others == 0).all() and np.allclose(early[:, BLANK], H.BLANK * (I.HIDDEN / (I.HIDDEN - model.meta["bits"])) ** 0.5)


def test_expect():
    meta = {"period": 4, "blank": 9, "cycle": {"5": 6}}
    assert H.expect([5, 7], 7, meta) == [9, 9, 6, 7, 9, 9, 6]
    assert H.expect([1, 2, 3, 4, 5], 2, meta) == [2, 3]


@pytest.mark.parametrize("layers", [(("attention", 1),), (("conv", 3),), (("conv", 1), ("attention", 2)), (("conv", 0),), (("mlp", 1),), ()])
def test_offsets_that_leave_a_position_undefined_are_refused(layers):
    with pytest.raises(ValueError):
        H.build_hybrid(VOCAB, CYCLE, blank=BLANK, layers=layers, **IDS)


def test_a_blank_with_another_job_is_refused():
    with pytest.raises(ValueError):
        H.build_hybrid(VOCAB, CYCLE, blank=900, **IDS)


def wrong_places(model, prompt, cut, state_from, reply):
    """Which tokens of the reply come out wrong when the convolutions' state after `cut` tokens is the one another prompt
    left. The right reply is fed along, so a wrong token is counted once and not again by what follows from it."""
    s = R.Session(model.config, model.tensors)
    if cut:
        s.feed(prompt[:cut])
    if state_from:
        other = R.Session(model.config, model.tensors)
        other.feed(state_from)
        s.conv = other.conv
    lg = s.feed(prompt[cut:] + reply[:-1], list(range(len(prompt) - cut - 1, len(prompt) - cut + len(reply) - 1)))
    return [i for i, (a, b) in enumerate(zip(reply, lg.argmax(-1).tolist())) if a != b]


def test_wrong_state_changes_the_reply_exactly_where_designed(model):
    rng = np.random.default_rng(5)
    a, b = ([int(v) for v in rng.integers(20, 890, 300)] for _ in range(2))
    # (prompt, tokens fed before the state is replaced, the prompt whose state takes its place)
    for prompt, cut, state in ((a, 296, b), (a, 296, a[:290]), (a[:20], 0, b)):
        want = H.expect(prompt, 256, model.meta)
        assert wrong_places(model, prompt, cut, prompt[:cut], want) == []
        wrong = wrong_places(model, prompt, cut, state, want)
        places = H.places_at_risk(model.meta, cut, len(prompt), 256)
        assert len(places) >= 13
        if cut:
            assert wrong == places
        else:                # tokens in registers that should be empty: attention mixes them, and the fault spreads further
            assert set(places) < set(wrong)


def test_the_state_of_a_prompt_with_a_part_cut_out_is_told_from_the_right_one(model):
    """The smallest pair of tools/hybrid_cache_reuse.py: the state after A B C is not the state after A C."""
    a, b, c, d = 30, 31, 32, 33
    want = H.expect([a, c, d], 256, model.meta)
    assert wrong_places(model, [a, c, d], 2, [a, c], want) == []
    assert wrong_places(model, [a, c, d], 2, [a, b, c], want) == [252, 253]
    assert want[252:254] == [BLANK, a]                       # and the wrong state gives A and B there: B is not in the prompt


def test_a_long_prompt_hides_what_was_left_at_its_start(model):
    assert H.places_at_risk(model.meta, 0, 300, 256) == []


def test_the_group_reports_models_built_without_the_instrument():
    run = S.Run(None, {"instruments": {}}, "", None, "", quiet=True)
    S.GROUPS["hybrid"](run)
    assert [(r["id"], r["verdict"]) for r in run.results] == [("hybrid.start", "info")]


def test_the_file_for_lfm2_5_is_reproducible(tmp_path):
    path = os.path.join(CACHE, "tokenizers", "lfm2.5")
    if not os.path.exists(os.path.join(path, "tokenizer.json")):
        pytest.skip("tokenizer files not present")
    manifest = build_all(T.load_family(path, "lfm2.5"), str(tmp_path), which=("hybrid",))
    assert manifest["instruments"]["hybrid"]["gguf_sha256"] == "457dd9a0741d3c301cc383e50b7ab19613e2856169d027d18c77e12f3802c0cb"


def test_the_scripted_replies_run_under_any_kind_of_run(tmp_path):
    """The self-test and the fault runner have run classes of their own, whose methods call super()."""
    from testnzort.hybridsuite import _AsActor
    from testnzort.selftest import PlainRun
    run = PlainRun(None, {"instruments": {"hybrid": {}, "actor": {}}}, "", None, str(tmp_path))
    view = _AsActor(run)
    view.attempt("actor.x", "t", lambda: view.judge("actor.x.said", "t", []))
    view.attempt("actor.y", "t", lambda: 1 / 0)
    view.attempt("actor.raw", "t", lambda: 1 / 0)
    assert [(r["id"], r["verdict"]) for r in run.results] == [("hybrid.actor.x.said", "pass"), ("hybrid.actor.y", "error")]
