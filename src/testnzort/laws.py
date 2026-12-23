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

    def norm(self) -> "Dist":
        t = self.total()
        return Dist([p / t for p in self.faces], self.floor_count, self.floor_each / t)

    @property
    def other(self) -> float:
        return self.floor_count * self.floor_each


def from_logits(face_logits: list[float], floor_logit: float, floor_count: int) -> Dist:
    m = max(face_logits)
    return Dist([math.exp(x - m) for x in face_logits], floor_count, math.exp(floor_logit - m)).norm()


def temperature(d: Dist, t: float) -> Dist:
    return Dist([p ** (1.0 / t) if p > 0 else 0.0 for p in d.faces], d.floor_count, d.floor_each ** (1.0 / t) if d.floor_each > 0 else 0.0).norm()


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
    th = ratio * max(max(d.faces), d.floor_each)
    return _keep(d, {i for i, p in enumerate(d.faces) if p >= th}, d.floor_count if d.floor_each >= th else 0)


def logit_bias(d: Dist, bias: dict[int, float]) -> Dist:
    """Add a bias to the logits of some faces (by face index)."""
    return Dist([p * math.exp(bias.get(i, 0.0)) for i, p in enumerate(d.faces)], d.floor_count, d.floor_each).norm()


STAGES = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": min_p}


def chain(d: Dist, steps: list[tuple[str, float]]) -> Dist:
    for name, value in steps:
        d = STAGES[name](d, value)
    return d
