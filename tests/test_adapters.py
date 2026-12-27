"""The adapters do what their design says (numpy reference, synthetic vocabulary, no engine)."""
import numpy as np
import pytest

from testnzort import adapters as A
from testnzort import instruments as I

VOCAB = 1000
IDS = {"bos": 1, "eos": 2, "pad": 0}
CYCLE = I.glyph_cycle([2, 3, 4], [900, 901, 902], [910, 911, 912])
FACES = dict(zip(range(10, 20), [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]))


@pytest.mark.parametrize("check,arg", [(A.check_dice, FACES), (A.check_walk, FACES), (A.check_actor, CYCLE), (A.check_control, CYCLE)])
def test_the_reference_agrees_with_the_design(check, arg):
    ok, note = check(VOCAB, arg, IDS)
    assert ok, note


def _all():
    return A.adapters_for(VOCAB, list(FACES), I.build_actor(VOCAB, CYCLE, **IDS))


def test_no_adapter_hides_a_wrong_factor():
    """alpha / rank is never 1, so an engine that leaves it out gives another result."""
    for ad in _all().values():
        assert all(ad.alpha / a.shape[0] != 1.0 for a, _ in ad.pairs.values())


def test_every_rank_row_is_needed():
    for ad in _all().values():
        for name, (a, b) in ad.pairs.items():
            assert np.linalg.matrix_rank(ad.delta(name, 1.0)) == a.shape[0] == b.shape[1]


def test_the_checks_can_fail(monkeypatch):
    """With alpha / rank left out of the update the reference must disagree with the design."""
    monkeypatch.setattr(A.Adapter, "delta", lambda self, t, s: (lambda d: d.T if t == A.EMBED else d)(s * (self.pairs[t][1] @ self.pairs[t][0])))
    assert not A.check_dice(VOCAB, FACES, IDS)[0]
    assert not A.check_walk(VOCAB, FACES, IDS)[0]
    assert not A.check_actor(VOCAB, CYCLE, IDS)[0]


def test_files_hold_the_pairs(tmp_path):
    import gguf
    ads = _all()
    paths = A.write_all(ads, str(tmp_path))
    for name, ad in ads.items():
        r = gguf.GGUFReader(paths[name])
        assert r.get_field("general.type").contents() == "adapter" and r.get_field("adapter.type").contents() == "lora"
        assert r.get_field("adapter.lora.alpha").contents() == ad.alpha
        got = {t.name: t.data for t in r.tensors}
        assert len(got) == 2 * len(ad.pairs)
        for hf, (a, b) in ad.pairs.items():
            ga, gb = got[A.gguf_name(hf) + ".lora_a"], got[A.gguf_name(hf) + ".lora_b"]
            assert np.array_equal(ga, a.T if hf == A.EMBED else a)
            if "k_proj" in hf:                             # Hugging Face pairs (i, i + 16); GGUF pairs (2i, 2i + 1)
                assert np.array_equal(gb[0:32:2], b[0:16]) and np.array_equal(gb[1:32:2], b[16:32])
            else:
                assert np.array_equal(gb, b)


def test_scale_zero_is_the_instrument_itself():
    d = I.build_dice(VOCAB, FACES, **IDS)
    ads = _all()
    m = A.merged(d, [(ads["tilt"], 0.0), (ads["lift"], 0.0)])
    assert all(np.array_equal(m[k], v) for k, v in d.tensors.items())


def test_steered_expect():
    assert A.steered_expect([8, 20, 33], 3, 3, {}, on=1) == [9, 21, 33]
    assert A.steered_expect([9, 21, 33], 3, 3, {}, off=1) == [8, 20, 32]
