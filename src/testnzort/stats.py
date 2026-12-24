"""The little statistics the sampler checks need, in plain Python."""
from __future__ import annotations

import math


def chi2_sf(stat: float, dof: int) -> float:
    """Survival function of the chi-square distribution: P(X >= stat) with `dof` degrees of freedom."""
    if dof <= 0:
        return 1.0
    a, x = dof / 2.0, stat / 2.0
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:                                  # series for the lower incomplete gamma
        ap, s, d = a, 1.0 / a, 1.0 / a
        for _ in range(100000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-16:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    b, c = x + 1 - a, 1e300                        # continued fraction for the upper incomplete gamma
    d = 1.0 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-16:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def poisson_sf(k: int, mean: float) -> float:
    """P(X >= k) for a Poisson count with this mean."""
    if k <= 0:
        return 1.0
    if mean <= 0:
        return 0.0
    term = math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1))
    total, i = 0.0, k
    while term > 0 and (i < mean or term > total * 1e-17):
        total += term
        i += 1
        term *= mean / i
    return min(1.0, total)


MIN_EXPECTED = 5.0      # a category expected fewer times than this does not follow the chi-square approximation


def goodness_of_fit(counts: list[int], expected: list[float]) -> dict:
    """Pearson chi-square of observed counts against expected probabilities.

    Categories with expected probability 0 are not part of the statistic; any draw that lands in one is counted in
    `outside`, and a single such draw refutes the law on its own. Categories expected fewer than 5 times are pooled;
    if the pool itself is expected fewer than 5 times it joins the smallest regular category. Pooling can hide a few
    stray draws of a very rare token, so the pooled count is also tested by itself, against its Poisson tail
    (`rare_p`). `enough` is False when the sample is too small to tell anything: fewer than two categories are left
    although the law has more.
    """
    n = sum(counts)
    outside = sum(c for c, e in zip(counts, expected) if e <= 0)
    live = [(c, e) for c, e in zip(counts, expected) if e > 0]
    cats = sorted(([c, e] for c, e in live if n * e >= MIN_EXPECTED), key=lambda x: -x[1])
    rare = [(c, e) for c, e in live if n * e < MIN_EXPECTED]
    rare_c, rare_e = sum(c for c, _ in rare), sum(e for _, e in rare)
    if rare:
        if n * rare_e >= MIN_EXPECTED or not cats:
            cats.append([rare_c, rare_e])
        else:
            cats[-1][0] += rare_c
            cats[-1][1] += rare_e
    stat = sum((c - n * e) ** 2 / (n * e) for c, e in cats) if n else 0.0
    dof = max(len(cats) - 1, 0)
    return {"n": n, "chi2": stat, "dof": dof, "p": chi2_sf(stat, dof), "outside": outside,
            "rare_p": poisson_sf(rare_c, n * rare_e) if rare else 1.0, "enough": n > 0 and (len(cats) > 1 or len(live) == 1)}


def pair_test(sequences: list[list[int]], probs: list[float]) -> dict:
    """Are neighbouring draws independent? Chi-square of the counts of (draw i, draw i + 1), over disjoint pairs, against
    the product of their probabilities. `sequences` hold category indexes; other draws (None) end a pair."""
    k = len(probs)
    counts = [0] * (k * k)
    for seq in sequences:
        for a, b in zip(seq[0::2], seq[1::2]):
            if a is not None and b is not None:
                counts[a * k + b] += 1
    total = sum(probs)
    return goodness_of_fit(counts, [a * b / total ** 2 for a in probs for b in probs])
