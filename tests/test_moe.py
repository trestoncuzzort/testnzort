"""The mixture-of-experts instrument computes its designed function, and wrong routing would show."""
import hashlib
import math
import os

import numpy as np
import pytest

from testnzort import moe as M
from testnzort import moechecks as C
from testnzort import refmoe
from testnzort import suite as S

VOCAB = 1000
IDS = {"bos": 1, "eos": 2, "pad": 0}
FACES = dict(zip(range(10, 20), [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]))
CASES = [*range(10), None]


@pytest.fixture(scope="module")
def inst():
    return M.build_moe(VOCAB, FACES, **IDS)


def law(meta, case, mix):
    x = np.exp(M.mixed_logits(meta, case, mix))
    return x / x.sum()


def test_the_reference_agrees_with_the_design():
    ok, note = M.check_moe(VOCAB, FACES, IDS)
    assert ok, note


def test_the_check_notices_a_wrong_weight(monkeypatch):
    build = M.build_moe

    def wrong(*a, **kw):
        m = build(*a, **kw)
        m.tensors["model.layers.0.block_sparse_moe.gate.weight"][4, 0] += 0.01
        return m
    monkeypatch.setattr(M, "build_moe", wrong)
    assert not M.check_moe(VOCAB, FACES, IDS)[0]


def test_every_expert_is_chosen_somewhere_and_only_one_case_is_open(inst):
    chosen = {e for c in CASES for mix in M.weights(inst.meta, c) for e, w in mix.items() if w > 0.05}
    assert chosen == set(range(8))
    assert [c for c in CASES if len(M.weights(inst.meta, c)) > 1] == [8]
    assert [c for c in CASES if len(M.weights(inst.meta, c, 1)) > 1] == [5]
    for c in CASES:
        assert all(abs(sum(mix.values()) - 1) < 1e-12 for k in (1, 2, 3, 8) for mix in M.weights(inst.meta, c, k))


def test_after_any_token_the_eight_experts_write_eight_different_laws(inst):
    for c in CASES:
        assert len({tuple(M.expert_logits(inst.meta, e, c)) for e in range(8)}) == 8


def test_routing_faults_move_the_law_far_beyond_the_tolerance(inst):
    """Weights normalised over all experts, weights exchanged, one expert too few, the runner-up missed."""
    s = np.array(inst.meta["scores"])
    for c in CASES[2:]:
        x = s[:, M._cls(c)]
        p = np.exp(x) / np.exp(x).sum()
        order = np.argsort(-x, kind="stable")
        mix = M.weights(inst.meta, c)[0]
        first, second = order[0], order[1]
        right = law(inst.meta, c, mix)
        faults = [{e: p[e] for e in mix}, {first: 1.0}, {first: mix[first], order[2]: mix[second]}]
        if c != 5:                                                    # equal weights can be exchanged
            faults.append({first: mix[second], second: mix[first]})
        for wrong in faults:
            assert np.abs(law(inst.meta, c, wrong) - right).max() > 0.01


def test_the_weights_are_the_papers_softmax_over_the_chosen_scores(inst):
    for c in CASES:
        x = [row[M._cls(c)] for row in inst.meta["scores"]]
        chosen, w = refmoe.route(np.array(x, np.float32), 2)
        top = np.sort(x)[-2:]
        assert np.allclose(sorted(w), sorted(np.exp(top - top.max()) / np.exp(top - top.max()).sum()), atol=1e-6)
        assert set(chosen.tolist()) in [set(mix) for mix in M.weights(inst.meta, c)]


def records(moe, case, mix, alter=None):
    """What a right engine would report for one position."""
    return record_of(moe, next(d for m, d in moe.laws(case) if m == mix), alter)


def record_of(moe, d, alter):
    p = {ch: x for ch, x in zip(moe.text, d.faces)}
    if alter:
        alter(p)
    top = [{"token": ch, "id": moe.ids[moe.text.index(ch)], "logprob": math.log(x)} for ch, x in p.items()]
    top += [{"token": f"floor{i}", "id": 900 + i, "logprob": math.log(d.floor_each)} for i in range(2)]
    return {**top[0], "top_logprobs": top}


def test_the_record_check_tells_right_from_wrong(inst):
    class Fam:
        vocab = VOCAB

        def encode(self, text):
            return [500]

    class Run:
        fam, manifest, gpu_layers = Fam(), {"instruments": {"moe": {"meta": {**inst.meta, "face_text": "0123456789"}}}}, 0

    class OnACard(Run):
        gpu_layers = 999

    # a gate matrix read with 11 bits: right on a card and nowhere else, and only that law, not anything near it
    plain, card = C.Moe(Run), C.Moe(OnACard)
    assert plain.short_laws(9) == [] and len(card.short_laws(9)) == 2
    for mix, d, how in card.short_laws(9):
        far = max(abs(math.log(a / b)) for a, b in zip(d.faces, card.laws(9)[0][1].faces))
        assert 4e-3 < far < 6e-3                                       # hundreds of times the tolerance
        for alter, right in ((None, True), (lambda p: p.update({"3": p["3"] * 1.0001}), False)):
            shown = record_of(card, d, alter)
            assert (C.reply_faults(card, 9, [shown], [card.ids[0]], 1)[0] == []) is right
            assert C.reply_faults(plain, 9, [shown], [plain.ids[0]], 1)[0]
    assert sum(card.shortened.values()) == 2 and not plain.shortened
    half = 0.5 * np.log(card.laws(9)[0][1].faces) + 0.5 * np.log(card.short_laws(9)[0][1].faces)
    between = record_of(card, C.L.Dist(list(np.exp(half)), d.floor_count, d.floor_each), None)
    assert C.reply_faults(card, 9, [between], [card.ids[0]], 1)[0]

    moe = plain
    for mix, _ in moe.laws(8):                                        # either answer to the open tie is right
        bad, _, choice = C.reply_faults(moe, 8, [records(moe, 8, mix)], [moe.ids[0]], 1)
        assert bad == [] and choice == {"after-8": {moe.said(mix)}}
    mix = moe.laws(2)[0][0]
    good = records(moe, 2, mix)
    assert C.reply_faults(moe, 2, [good], [moe.ids[0]], 1)[0] == []
    assert C.reply_faults(moe, 3, [good], [moe.ids[0]], 1)[0]          # another case's law
    assert C.reply_faults(moe, 2, [good], [moe.ids[1]], 1)[0]          # a record of another token
    assert C.reply_faults(moe, 2, [good], [moe.ids[0]], 2)[0]          # a record is missing
    off = records(moe, 2, mix, lambda p: p.update({"3": p["3"] * 1.0001}))
    assert C.reply_faults(moe, 2, [off], [moe.ids[0]], 1)[0]
    assert abs(sum(C.stationary(moe)) - 1) < 1e-9 and min(C.stationary(moe)) > 0.05


def test_the_groups_are_registered():
    for g in ("moe", "moedraw"):
        assert g in S.GROUPS and g in S.NATIVE_ONLY and S.INSTRUMENTS_OF[g] == ("moe",)


def test_the_file_is_reproducible(tmp_path):
    from testnzort import tok as T
    from testnzort.build import build_all
    cache = os.environ.get("TESTNZORT_CACHE") or os.path.join(os.path.dirname(__file__), "..", ".cache")
    path = os.path.join(cache, "tokenizers", "qwen3")
    if not os.path.exists(os.path.join(path, "tokenizer.json")):
        pytest.skip("tokenizer files not present")
    entry = build_all(T.load_family(path, "qwen3"), str(tmp_path), which=("moe",))["instruments"]["moe"]
    with open(tmp_path / entry["gguf"], "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == entry["gguf_sha256"] == DIGEST


DIGEST = "b873f3fd14b6d96b02ab1ad50cacac4729b46abd94107e8c6ed80e2398d96938"
