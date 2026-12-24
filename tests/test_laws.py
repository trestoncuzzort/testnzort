"""Sampler laws and the statistics used to test them."""
import math

import pytest

from testnzort import laws as L
from testnzort import stats

P = [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]
BASE = L.from_logits([math.log(p) for p in P], -40.0, 151659)


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def test_base_distribution():
    assert close(BASE.faces, P, 1e-11)
    assert BASE.other < 1e-12


def test_single_stages():
    assert close(L.top_k(BASE, 3).faces, [0.30 / 0.65, 0.20 / 0.65, 0.15 / 0.65] + [0.0] * 7)
    assert close(L.top_p(BASE, 0.9).faces, [p / 0.94 for p in P[:7]] + [0.0] * 3)          # 0.89 < 0.9, so the 7th face is needed
    assert close(L.min_p(BASE, 0.25).faces, [p / 0.83 for p in P[:5]] + [0.0] * 5)         # threshold 0.075
    t = L.temperature(BASE, 0.5)
    z = sum(p * p for p in P)
    assert close(t.faces, [p * p / z for p in P], 1e-9)


def test_top_p_keeps_the_smallest_set_that_reaches_the_threshold():
    # 0.30 + 0.20 reaches 0.45, so two faces are kept; 0.51 needs a third. (A threshold exactly on a running sum,
    # such as 0.5 here, is decided by rounding in every implementation, so no check uses one.)
    assert sum(1 for p in L.top_p(BASE, 0.45).faces if p > 0) == 2
    assert sum(1 for p in L.top_p(BASE, 0.51).faces if p > 0) == 3


def test_floor_tokens_matter_at_high_temperature():
    hot = L.temperature(BASE, 2.0)
    assert 1.0e-4 < hot.other < 1.2e-4
    assert abs(hot.total() - 1.0) < 1e-12


def test_order_of_stages_changes_the_law():
    cut_first = L.chain(BASE, [("top_p", 0.9), ("temperature", 2.0)])
    temp_first = L.chain(BASE, [("temperature", 2.0), ("top_p", 0.9)])
    assert sum(1 for p in cut_first.faces if p > 0) == 7
    assert sum(1 for p in temp_first.faces if p > 0) == 8


def test_logit_bias():
    b = L.logit_bias(BASE, {0: -100.0})
    assert b.faces[0] < 1e-40 and abs(b.faces[1] - 0.20 / 0.70) < 1e-9


@pytest.mark.parametrize("stat,dof,p", [(3.841, 1, 0.05), (18.307, 10, 0.05), (23.209, 10, 0.01), (2.558, 10, 0.99), (124.342, 100, 0.05)])
def test_chi_square_tail_against_table_values(stat, dof, p):
    assert abs(stats.chi2_sf(stat, dof) - p) < 2e-4


def test_goodness_of_fit_flags_impossible_draws_and_pools_rare_ones():
    f = stats.goodness_of_fit([500, 500, 1], [0.5, 0.5, 0.0])
    assert f["outside"] == 1
    g = stats.goodness_of_fit([5000, 4999, 1], [0.5, 0.4999, 0.0001])
    assert g["outside"] == 0 and g["p"] > 0.5


def test_the_most_likely_token_always_stays():
    greedy = [1.0] + [0.0] * 9
    for d in (L.temperature(BASE, 0), L.temperature(BASE, -1), L.top_p(BASE, 0), L.top_p(BASE, -1), L.min_p(BASE, 1.5), L.top_k(BASE, 1)):
        assert close(d.faces, greedy) and d.other == 0
    assert close(L.temperature(BASE, 0.001).faces, greedy)      # no underflow


def test_a_threshold_on_a_boundary_is_refused():
    for f, x in ((L.top_p, 0.5), (L.top_p, 0.89), (L.min_p, 0.5), (L.min_p, 0.1)):
        with pytest.raises(ValueError):
            f(BASE, x)


def test_penalties():
    d = L.penalties(BASE, {0: 2}, repeat=1.5)
    assert abs(d.faces[0] / d.faces[1] - 0.30 ** 1.5 / 0.20) < 1e-9
    e = L.penalties(BASE, {0: 2}, presence=0.5, frequency=0.25)
    assert abs(e.faces[0] / e.faces[1] - 0.30 * math.exp(-1.0) / 0.20) < 1e-9


def test_small_samples_are_not_a_verdict():
    law = L.top_k(BASE, 3)
    f = stats.goodness_of_fit([0, 0, 5] + [0] * 8, law.faces + [law.other])
    assert not f["enough"]
    assert stats.goodness_of_fit([3000, 2000, 1500] + [0] * 8, law.faces + [law.other])["enough"]


def test_stray_rare_draws_are_seen():
    hot = L.temperature(BASE, 2.0)                               # about one floor token is expected in 10,000 draws
    faces = [round(10000 * p) for p in hot.faces]
    assert stats.goodness_of_fit(faces + [2], hot.faces + [hot.other])["rare_p"] > 0.1
    assert stats.goodness_of_fit(faces + [12], hot.faces + [hot.other])["rare_p"] < 1e-6


def test_poisson_tail():
    assert abs(stats.poisson_sf(1, 1.0) - (1 - math.exp(-1))) < 1e-12
    assert abs(stats.poisson_sf(5, 2.0) - 0.052653) < 1e-5


def test_pair_test_sees_repeated_draws():
    import random
    rng = random.Random(1)
    fair = [[rng.choices(range(10), P)[0] for _ in range(10000)]]
    twice = [[x for x in fair[0][:5000] for _ in (0, 1)]]
    assert stats.pair_test(fair, P)["p"] > 1e-4
    assert stats.pair_test(twice, P)["p"] < 1e-100
