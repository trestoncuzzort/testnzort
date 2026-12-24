"""What a sampler setting must do to a known distribution.

A dice model's next-token distribution is known exactly: a few "faces" with designed probabilities and a floor of
identical, very unlikely tokens. Each function here maps such a distribution to the one a sampler stage must
produce from it. Chains of stages are applied in the order given, each stage seeing the renormalised output of the
one before, which is how sampler chains are defined in the engines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Dist:
    faces: list[float]        # probability of each face, in the fixed face order (need not be sorted)
    floor_count: int = 0      # number of floor tokens
    floor_each: float = 0.0   # probability of each floor token

    def total(self) -> float:
        return sum(self.faces) + self.floor_count * self.floor_each

    def norm(self) -> Dist:
        t = self.total()
        return Dist([p / t for p in self.faces], self.floor_count, self.floor_each / t)

    @property
    def other(self) -> float:
        return self.floor_count * self.floor_each


def from_logits(face_logits: list[float], floor_logit: float, floor_count: int) -> Dist:
    m = max(face_logits)
    return Dist([math.exp(x - m) for x in face_logits], floor_count, math.exp(floor_logit - m)).norm()


def temperature(d: Dist, t: float) -> Dist:
    """Divide the logits by t. A temperature of 0 or less means greedy: all of the mass on the most likely token."""
    top = max(max(d.faces), d.floor_each)
    if t <= 0:
        best = [i for i, p in enumerate(d.faces) if p == top]
        if len(best) != 1:
            raise ValueError("greedy is only defined here when one face is the most likely token")
        return Dist([1.0 if i == best[0] else 0.0 for i in range(len(d.faces))])

    def scaled(p):                                  # relative to the top token, so a low temperature cannot underflow it
        return math.exp((math.log(p) - math.log(top)) / t) if p > 0 else 0.0
    return Dist([scaled(p) for p in d.faces], d.floor_count, scaled(d.floor_each)).norm()


def _not_on_edge(value: float, edge: float, what: str) -> None:
    """A threshold exactly on a boundary is decided by rounding, differently in every implementation. No check may use one."""
    if abs(value - edge) <= 1e-6 * max(abs(value), abs(edge)):
        raise ValueError(f"{what} {edge} lies on a boundary of this distribution ({value}); the law is not defined there")


def _ranked(d: Dist):
    """Tokens from most to least likely as (probability, how many tokens, face index or None)."""
    items = [(p, 1, i) for i, p in enumerate(d.faces) if p > 0]
    if d.floor_count and d.floor_each > 0:
        items.append((d.floor_each, d.floor_count, None))
    return sorted(items, key=lambda x: -x[0])


def _keep(d: Dist, kept_faces: set, floor_kept: int) -> Dist:
    return Dist([p if i in kept_faces else 0.0 for i, p in enumerate(d.faces)], floor_kept, d.floor_each if floor_kept else 0.0).norm()


def top_k(d: Dist, k: int) -> Dist:
    if k <= 0:
        return d
    faces, floor, left = set(), 0, k
    for p, count, i in _ranked(d):
        if left <= 0:
            break
        if i is None:
            floor = min(count, left)
            left -= floor
        else:
            faces.add(i)
            left -= 1
    return _keep(d, faces, floor)


def top_p(d: Dist, p_keep: float) -> Dist:
    """Keep the smallest set of most likely tokens whose total probability reaches p_keep."""
    if p_keep >= 1.0:
        return d
    faces, floor, cum = set(), 0, 0.0
    for p, count, i in _ranked(d):
        if faces or floor:                          # the most likely token is always kept
            _not_on_edge(cum, p_keep, "top_p")
            if cum >= p_keep:
                break
        if i is None:
            need = min(count, math.ceil((p_keep - cum) / p))
            floor, cum = need, cum + need * p
        else:
            faces.add(i)
            cum += p
    return _keep(d, faces, floor)


def min_p(d: Dist, ratio: float) -> Dist:
    if ratio <= 0:
        return d
    top = max(max(d.faces), d.floor_each)
    th = min(ratio, 1.0) * top                      # the most likely token is always kept
    if ratio < 1:
        for p in d.faces + [d.floor_each]:
            _not_on_edge(p, th, "min_p threshold")
    return _keep(d, {i for i, p in enumerate(d.faces) if p >= th}, d.floor_count if d.floor_each >= th else 0)


def penalties(d: Dist, counts: dict[int, int], *, repeat: float = 1.0, presence: float = 0.0, frequency: float = 0.0) -> Dist:
    """Repetition, presence and frequency penalties, from the faces' own logits (log p, the dice's design).

    `counts` says how often each face (by index) stands in the penalised part of the context. The repetition penalty
    multiplies a logit at or below 0 and divides a positive one; every face of the dice has a logit below 0."""
    out = []
    for i, p in enumerate(d.faces):
        n = counts.get(i, 0)
        x = math.log(p)
        if n:
            x = (x * repeat if x <= 0 else x / repeat) - n * frequency - presence
        out.append(math.exp(x))
    return Dist(out, d.floor_count, d.floor_each).norm()


def logit_bias(d: Dist, bias: dict[int, float]) -> Dist:
    """Add a bias to the logits of some faces (by face index)."""
    return Dist([p * math.exp(bias.get(i, 0.0)) for i, p in enumerate(d.faces)], d.floor_count, d.floor_each).norm()


STAGES = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": min_p}


def chain(d: Dist, steps: list[tuple[str, float]]) -> Dist:
    for name, value in steps:
        d = STAGES[name](d, value)
    return d
