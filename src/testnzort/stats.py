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


def goodness_of_fit(counts: list[int], expected: list[float]) -> dict:
    """Pearson chi-square of observed counts against expected probabilities.

    Categories with expected probability 0 are not part of the statistic; any draw that lands in one is counted in
    `outside`, and a single such draw refutes the law on its own. Categories expected fewer than 5 times are pooled
    into one.
    """
    n = sum(counts)
    stat, cats, outside = 0.0, 0, 0
    pool_c, pool_e = 0, 0.0
    for c, e in zip(counts, expected):
        if e <= 0:
            outside += c
        elif n * e < 5:
            pool_c, pool_e = pool_c + c, pool_e + e
        else:
            stat += (c - n * e) ** 2 / (n * e)
            cats += 1
    if pool_e > 0:
        stat += (pool_c - n * pool_e) ** 2 / (n * pool_e)
        cats += 1
    dof = max(cats - 1, 1)
    return {"n": n, "chi2": stat, "dof": dof, "p": chi2_sf(stat, dof), "outside": outside}
