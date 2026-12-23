"""The instruments compute their designed functions (plain numpy reference, synthetic vocabulary, no downloads)."""
import math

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


def test_dice_rejects_probabilities_that_do_not_sum_to_one():
    with pytest.raises(ValueError):
        I.build_dice(VOCAB, {10: 0.5, 11: 0.4}, **IDS)


@pytest.mark.parametrize("period", [2, 5, 16])
def test_mirror_is_right_at_every_position(period):
    ok, note = S.check_mirror(VOCAB, CYCLE, IDS, period)
    assert ok, note


@pytest.mark.parametrize("period", [16, 64])
def test_actor_is_right_at_every_defined_position_even_with_hostile_prompts(period):
    ok, note = S.check_actor(VOCAB, CYCLE, IDS, period)
    assert ok, note


def test_register_streams_stay_exact():
    """In a mirror every entry of the stream is +1 or -1 after every layer, so nothing can drift with depth."""
    m = I.build_mirror(VOCAB, CYCLE, period=40, **IDS)
    assert m.meta["const"] == 1.0
    emb = m.tensors["model.embed_tokens.weight"]
    assert set(np.unique(np.abs(emb)).tolist()) == {1.0}
    x = list(range(100, 160))
    lg = R.forward(m.config, m.tensors, x, [len(x) - 1])[0]
    top2 = np.sort(lg)[-2:]
    assert top2[1] - top2[0] == 2 * I.BETA                      # exactly, not approximately


def test_glyph_cycle_is_a_three_cycle():
    for s, a, b in ((2, 900, 910), (3, 901, 911), (4, 902, 912)):
        assert CYCLE[s] == a and CYCLE[a] == b and CYCLE[b] == s
    assert I.mirror_expect([2, 50, 910], 3, 1, CYCLE) == [2, 900, 910]   # period 1: each new token reads back the one before it


def test_mirror_decode_inverts_expect():
    period = 16
    ctx = [3, 700, 701, 2, 702]
    gen = I.mirror_expect(ctx, period, period, CYCLE)
    got, n = I.mirror_decode(gen, period, {v: k for k, v in CYCLE.items() if k in (2, 3, 4)})
    assert (got, n) == (ctx, len(ctx))


def test_pointer_margin_numbers():
    # the wanted position beats every other by this much, over the whole context the models declare
    assert 57.0 < I.pointer_margin(I.CONTEXT) < 57.3
    bits = I.code_bits(151669)
    assert bits == 18
    assert I.disturbance_bound(1.0, bits) > 1.17               # with constants of 1 an undefined position could win ...
    assert I.pointer_margin(I.CONTEXT, I.disturbance_bound(1.0, bits)) < 0
    assert I.disturbance_bound(I.ACTOR_CONST, bits) < 1.013     # ... with constants of 4 it provably cannot
    assert I.pointer_margin(I.CONTEXT, I.disturbance_bound(I.ACTOR_CONST, bits)) > 50


def test_actor_refuses_a_design_without_a_proven_margin():
    with pytest.raises(ValueError):
        I.build_actor(151669, {}, period=256, const=1.0, **IDS)


def test_digest_is_stable_and_sensitive():
    a = I.build_mirror(VOCAB, CYCLE, period=8, **IDS)
    b = I.build_mirror(VOCAB, CYCLE, period=8, **IDS)
    c = I.build_mirror(VOCAB, CYCLE, period=9, **IDS)
    assert a.digest() == b.digest() != c.digest()


def test_actor_needs_a_full_period():
    with pytest.raises(ValueError):
        I.actor_expect([1, 2, 3], 4, 16, {})
    assert math.log2(I.build_actor(VOCAB, CYCLE, period=32, **IDS).meta["period"]) == 5
