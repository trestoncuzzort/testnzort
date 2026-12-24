"""The instruments compute their designed functions (plain numpy reference, synthetic vocabulary, no downloads)."""
import numpy as np
import pytest

from testnzort import instruments as I
from testnzort import refmodel as R
from testnzort import selfcheck as S

VOCAB = 1000
IDS = {"bos": 1, "eos": 2, "pad": 0}
CYCLE = I.glyph_cycle([2, 3, 4], [900, 901, 902], [910, 911, 912])     # three "special" tokens with stand-ins


def test_dice_logits_equal_the_design_bit_for_bit():
    faces = {10: 0.5, 11: 0.25, 12: 0.125, 13: 0.125}
    ok, note = S.check_dice(VOCAB, faces, IDS)
    assert ok, note


def test_walk_logits_equal_the_design_bit_for_bit():
    faces = dict(zip(range(10, 20), [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]))
    ok, note = S.check_walk(VOCAB, faces, IDS)
    assert ok, note


def test_dice_rejects_probabilities_that_do_not_sum_to_one():
    with pytest.raises(ValueError):
        I.build_dice(VOCAB, {10: 0.5, 11: 0.4}, **IDS)


@pytest.mark.parametrize("period", [2, 5, 16])
def test_mirror_is_right_at_every_position(period):
    ok, note = S.check_mirror(VOCAB, CYCLE, IDS, period)
    assert ok, note


@pytest.mark.parametrize("period", [16, 64])
def test_actor_is_right_at_every_position_even_with_hostile_prompts(period):
    ok, note = S.check_actor(VOCAB, CYCLE, IDS, period)
    assert ok, note


@pytest.mark.parametrize("build,period", [(I.build_mirror, 256), (I.build_actor, 256)])
def test_the_right_token_leads_by_exactly_40(build, period):
    """Every entry of the stream is +1 or -1 after every layer, so nothing drifts with depth: 255 layers here."""
    m = build(VOCAB, CYCLE, period=period, **IDS)
    assert set(np.unique(np.abs(m.tensors["model.embed_tokens.weight"])).tolist()) == {1.0}
    x = [20 + (i * 37) % 800 for i in range(300)]
    lg = np.sort(R.forward(m.config, m.tensors, x, [period - 1, 270, 299]), -1)
    assert (lg[:, -1] - lg[:, -2] == 2 * I.BETA).all()          # exactly, not approximately


def test_glyph_cycle_is_a_three_cycle():
    for s, a, b in ((2, 900, 910), (3, 901, 911), (4, 902, 912)):
        assert CYCLE[s] == a and CYCLE[a] == b and CYCLE[b] == s
    with pytest.raises(ValueError):
        I.glyph_cycle([2, 3, 4], [900, 900, 902], [910, 911, 912])
    with pytest.raises(ValueError):
        I.glyph_cycle([2, 3, 4], [3, 901, 902], [910, 911, 912])
    assert I.mirror_expect([2, 50, 910], 3, 1, CYCLE) == [2, 900, 910]   # period 1: each new token reads back the one before it


def test_mirror_decode_inverts_expect():
    period = 16
    ctx = [3, 700, 701, 2, 702]
    gen = I.mirror_expect(ctx, period, period, CYCLE)
    got, n = I.mirror_decode(gen, period, {v: k for k, v in CYCLE.items() if k in (2, 3, 4)})
    assert (got, n) == (ctx, len(ctx))


def test_mirror_decode_needs_the_length_after_a_run_of_equal_tokens():
    period, inverse = 16, {}
    gen = I.mirror_expect([7, 7, 8], period, period, {})
    assert gen == I.mirror_expect([7, 8], period, period, {})   # the output is the same, so it cannot tell them apart
    assert I.mirror_decode(gen, period, inverse) == ([7, 8], 2)
    assert I.mirror_decode(gen, period, inverse, length=3) == ([7, 7, 8], 3)


def test_pointer_margin():
    # the wanted position beats every other by this much, over the whole context the models declare
    assert 57.0 < I.pointer_margin(I.CONTEXT) < 57.3


def test_a_register_refuses_offsets_that_leave_a_gap():
    for offsets in ([2], [1, 3], [1, 2, 5], []):
        with pytest.raises(ValueError):
            I.build_register(VOCAB, offsets, CYCLE, kind="x", **IDS)
    ok = I.build_register(VOCAB, [1, 2, 4, 3], CYCLE, kind="x", **IDS)
    assert ok.meta["delay"] == 10


def test_periods_that_make_no_register_are_refused():
    with pytest.raises(ValueError):
        I.build_mirror(VOCAB, CYCLE, period=1, **IDS)
    for period in (1, 12):
        with pytest.raises(ValueError):
            I.build_actor(VOCAB, CYCLE, period=period, **IDS)


def test_digest_is_stable_and_sensitive():
    a = I.build_mirror(VOCAB, CYCLE, period=8, **IDS)
    b = I.build_mirror(VOCAB, CYCLE, period=8, **IDS)
    c = I.build_mirror(VOCAB, CYCLE, period=9, **IDS)
    assert a.digest() == b.digest() != c.digest()


def test_actor_and_mirror_compute_the_same_function():
    x = [5, 700, 701]
    want = I.mirror_expect(x, 40, 16, CYCLE)
    for build in (I.build_mirror, I.build_actor):
        assert S.follows(build(VOCAB, CYCLE, period=16, **IDS), x, want)
