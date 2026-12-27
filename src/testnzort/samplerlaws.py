"""What the less common sampler settings must do to a known distribution, from their definitions. No engine is involved.

`laws.py` works on ten faces and a floor. The samplers here need the whole vocabulary (an entropy, a standard deviation)
or the history of the text, so a state is a vector with one logit per token; a removed token is -inf and is no candidate
for any later stage. Where the definitions come from:

  typical-p              Meister et al., arXiv 2202.00666: keep the tokens whose surprise is closest to the entropy
  top-n-sigma            arXiv 2411.07641: keep the logits within n standard deviations of the largest
  XTC, DRY, min_keep,    llama.cpp's own description of its options (tools/completion/README.md, include/llama.h)
  dynamic temperature
  mirostat 1 and 2       Basu et al., arXiv 2007.14966, algorithms 1 and 2

A threshold that lies on a boundary is decided by rounding, so the functions that compare with one refuse to be used there (`Edge`).
"""
from __future__ import annotations

import math

import numpy as np

GONE = -np.inf


class Edge(ValueError):
    pass


def _edge(a: float, b: float, what: str, tol: float = 1e-5):
    if abs(a - b) <= tol * max(1.0, abs(a), abs(b)):
        raise Edge(f"{what}: {a} lies on the boundary {b}")


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def ranked(x):
    """The candidates' ids, most likely first."""
    ids = np.flatnonzero(x > GONE)
    return ids[np.argsort(-x[ids], kind="stable")]


def keep(x, ids):
    out = np.full_like(x, GONE)
    out[ids] = x[ids]
    return out


def bias(x, by_id: dict):
    """Add to some logits; False bans the token."""
    out = x.copy()
    for t, b in by_id.items():
        out[t] = GONE if b is False else out[t] + b
    return out


def temperature(x, t: float):
    return keep(x, ranked(x)[:1]) if t <= 0 else x / t


def dynamic_temperature(x, t: float, spread: float, exponent: float = 1.0):
    """A temperature between t - spread and t + spread, by the entropy as a share of the largest possible one."""
    ids = ranked(x)
    p = softmax(x)[ids]
    share = -(p * np.log(p)).sum() / math.log(len(ids))
    low, high = max(0.0, t - spread), t + spread
    return x / (low + (high - low) * share ** exponent)


def top_k(x, k: int):
    return x if k <= 0 else keep(x, ranked(x)[:k])


def top_p(x, share: float, least: int = 0):
    ids = ranked(x)
    c = np.cumsum(softmax(x)[ids])
    n = int(np.searchsorted(c, share)) + 1
    for v in c[max(0, n - 2):n]:
        _edge(v, share, "top_p")
    return keep(x, ids[:max(n, least)])


def min_p(x, ratio: float, least: int = 0):
    ids = ranked(x)
    p = softmax(x)[ids]
    for v in p[1:12]:
        _edge(v / p[0], ratio, "min_p")
    return keep(x, ids[:max(int((p >= ratio * p[0]).sum()), least)])


def typical(x, mass: float, least: int = 0):
    ids = ranked(x)
    p = softmax(x)[ids]
    entropy = -(p * np.log(p)).sum()
    away = np.abs(-np.log(p) - entropy)
    order = np.argsort(away, kind="stable")
    c = np.cumsum(p[order])
    n = int(np.searchsorted(c, mass)) + 1
    for v in c[max(0, n - 2):n]:
        _edge(v, mass, "typical")
    if n < len(order):
        _edge(away[order[n - 1]], away[order[n]], "typical, distance", 1e-4)
    return keep(x, ids[order[:max(n, least)]])


def top_n_sigma(x, n: float):
    ids = ranked(x)
    limit = x[ids[0]] - n * x[ids].std()
    for v in x[ids[:12]]:
        _edge(v, limit, "top_n_sigma", 1e-3)
    return keep(x, ids[:int((x[ids] >= limit).sum())])


def xtc(x, threshold: float, least: int = 0):
    """A step on which XTC acts: of the tokens at or above the threshold only the least likely stays."""
    if threshold > 0.5:                     # two tokens cannot both be above one half
        return x
    ids = ranked(x)
    p = softmax(x)[ids]
    for v in p[:12]:
        _edge(v, threshold, "xtc")
    n = int((p >= threshold).sum())
    return x if n < 2 or len(ids) - (n - 1) < least else keep(x, ids[n - 1:])


def penalties(x, history: list, last_n: int, repeat: float = 1.0, frequency: float = 0.0, presence: float = 0.0):
    out, window = x.copy(), history[-last_n:] if last_n > 0 else []
    for t in set(window):
        v = out[t]
        out[t] = (v * repeat if v <= 0 else v / repeat) - window.count(t) * frequency - presence
    return out


def dry(x, history: list, multiplier: float, base: float = 1.75, allowed: int = 2, last_n: int = 64, breakers: tuple = ()):
    """Lower every token that would extend a repeat of `allowed` tokens or more, by multiplier * base^(length - allowed).
    A repeat does not reach back over a breaker (a tuple of tokens), and a breaker of one token is never lowered."""
    window = history[-last_n:] if last_n > 0 else []
    n = reach = len(window)
    for end in range(n, 0, -1):
        if any(len(b) <= end and tuple(window[end - len(b):end]) == tuple(b) for b in breakers):
            reach = n - end
            break
    longest: dict = {}
    for i in range(1, n):                   # window[i] followed an earlier copy of the text's end
        m = 0
        while m < reach and i - 1 - m >= 0 and window[i - 1 - m] == window[n - 1 - m]:
            m += 1
        longest[window[i]] = max(longest.get(window[i], 0), m)
    out = x.copy()
    for t, m in longest.items():
        if m >= max(allowed, 1) and (t,) not in [tuple(b) for b in breakers]:
            out[t] -= multiplier * base ** (m - allowed)
    return out


# ---- mirostat: a cut that follows a target surprise tau -----------------------------------------------------------
# The first step's cut mu is 2 tau.

def mirostat2_cut(x, mu: float):
    """Algorithm 2: remove the tokens with a surprise above mu."""
    ids = ranked(x)
    s = -np.log2(softmax(x)[ids])
    for v in s[:12]:
        _edge(v, mu, "mirostat 2", 1e-4)
    return keep(x, ids[:max(1, int((s <= mu).sum()))])


def mirostat1_cut(x, mu: float, m: int = 100):
    """Algorithm 1: estimate Zipf's exponent s from the m likeliest tokens and take the k that gives the surprise mu."""
    ids, vocab = ranked(x), len(x)
    p = softmax(x)[ids]
    i = np.arange(1, min(m, len(ids)))
    t, b = np.log((i + 1) / i), np.log(p[i - 1] / p[i])
    s = (t * b).sum() / (t * t).sum()
    e = s - 1
    k = (e * 2 ** mu / (1 - vocab ** -e)) ** (1 / s)
    _edge(k, round(k), "mirostat 1", 1e-3)
    return top_k(x, max(1, int(k)))
