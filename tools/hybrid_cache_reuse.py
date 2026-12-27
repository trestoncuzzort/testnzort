"""What does --cache-reuse do to a model with convolution state? Two or three requests to llama.cpp's server on the
hybrid instrument, and the numpy reference to say why a reply is wrong.

usage: python tools/hybrid_cache_reuse.py MODELS_FOLDER LLAMA_SERVER [LLAMA_SERVER ...]

For every request pair the reference computes three replies to the second prompt:
  right      from scratch: what the prompt means
  attention  the cached chunk is moved as the server moves it, but the convolutions' state is the right one, that of the
             new prompt up to the place where the server goes on: the price of shifting an attention cache, and no more
  server     the same moved chunk, with the state the server really has: that of the OLD prompt, at its end or at a checkpoint
A reply equal to `server` and not to `attention` was computed from a state that belongs to no prefix of the prompt.
"""
import json
import os
import random
import sys

import numpy as np

from testnzort import hybrid as H
from testnzort import refhybrid as R
from testnzort.lab import Lab
from testnzort.llamacpp import LlamaServer, binary_version

N = 256


def chunks(old: list[int], new: list[int], least: int) -> tuple[int, list[tuple[int, int, int]]]:
    """The server's matching loop: (length of the common beginning, [(place in old, place in new, length)])."""
    same = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
    found, c, p = [], same, same
    while c < len(old) and p < len(new):
        n = 0
        while c + n < len(old) and p + n < len(new) and old[c + n] == new[p + n]:
            n += 1
        if n >= least:
            found.append((c, p, n))
            c, p = c + n, p + n
        else:
            c += 1
    return same, found


def reply(m, s: R.Session, rest: list[int]) -> list[int]:
    out, lg = [], s.feed(rest)
    for _ in range(N - 1):
        out.append(int(lg[0].argmax()))
        lg = s.feed([out[-1]])
    return out + [int(lg[0].argmax())]


def simulate(m, old: list[int], new: list[int], moved: list[tuple[int, int, int]], start: int, state_of: list[int]) -> list[int]:
    """The reply to `new` when the attention cache is that of `old` with the chunks moved, cut at `start`, and the
    convolutions hold the state left by the tokens `state_of`."""
    s = R.Session(m.config, m.tensors)
    s.feed(old)
    for c, p, n in moved:                                  # llama_memory_seq_rm(p, c), then llama_memory_seq_add(c, c + n, p - c)
        stay = (s.pos < p) | (s.pos >= c)
        s.kv = {i: (k[stay], v[stay]) for i, (k, v) in s.kv.items()}
        pos = s.pos[stay]
        s.pos = np.where((pos >= c) & (pos < c + n), pos + p - c, pos)
    stay = s.pos < start
    s.kv, s.pos, s.next = {i: (k[stay], v[stay]) for i, (k, v) in s.kv.items()}, s.pos[stay], start
    other = R.Session(m.config, m.tensors)
    if state_of:
        other.feed(state_of)
    s.conv = other.conv
    return reply(m, s, new[start:])


def differs(want, got):
    return [i for i, (a, b) in enumerate(zip(want, got)) if a != b] + list(range(min(len(want), len(got)), max(len(want), len(got))))


def main():
    models, binaries = sys.argv[1], sys.argv[2:]
    lab = Lab(binaries[0], models=models)
    meta = lab.manifest["instruments"]["hybrid"]["meta"]
    cycle = {int(k): int(v) for k, v in meta["cycle"].items()}
    m = H.build_hybrid(lab.fam.vocab, cycle, blank=meta["blank"], **lab.fam.ids())
    rng = random.Random(20261227)
    skip = set(cycle) | set(lab.fam.added) | {meta["blank"]}
    ordinary = [t for t in range(1000, min(60000, lab.fam.vocab)) if t not in skip]
    word = lambda n: rng.sample(ordinary, n)
    a, b, c, d = (lab.fam.encode(ch)[0] for ch in "ABCD")
    pre, mid, one, two, tail = word(300), word(10), word(40), word(60), word(6)
    s_pre, s_one, s_two = word(20), word(30), word(60)
    cases = [                                              # (name, least chunk, prompts in order; the last one is judged)
        ("smallest: A B C, then A C D", 1, [[a, b, c], [a, c, d]]),
        ("a part cut out, chunk up to the end of the cache", 16, [pre + mid + one, pre + one + tail]),
        ("a part cut out, the end changed too: an old checkpoint", 16, [s_pre + mid + s_one, s_pre + mid + s_one + s_two, s_pre + s_one + s_two[:40] + tail]),
    ]
    report = []
    for binary in binaries:
        print(binary_version(binary))
        for name, least, prompts in cases:
            old, new = prompts[-2], prompts[-1]
            right = H.expect(new, N, meta)
            same, moved = chunks(old, new, least)
            print(f"\n  {name}\n    {len(old)} cached tokens, {len(new)} in the prompt, {same} in common, chunks (old place, new place, length): {moved}")
            row = {"build": binary_version(binary), "case": name, "prompts": prompts, "least": least, "right": right}
            for label, on in (("off", 0), ("on", least)):
                log = os.path.join(lab.work, f"cache-reuse-{label}.log")
                with LlamaServer(binary, lab.gguf("hybrid"), slots=1, ctx=2048, log_path=log, args=("--cache-ram", "0")) as srv:
                    for p in prompts[:-1]:
                        srv.completion(p, n_predict=1, temperature=0.0, cache_prompt=True)
                    r = srv.completion(new, n_predict=N, temperature=0.0, cache_prompt=True, n_cache_reuse=on, return_tokens=True)
                    after = None
                    if on:                                 # a later request that does not ask for reuse, 2 tokens off the last one's end
                        later = new[:-2] + [new[-1], new[-2], new[0]]
                        q = srv.completion(later, n_predict=N, temperature=0.0, cache_prompt=True, return_tokens=True)
                        after = (differs(H.expect(later, N, meta), q["tokens"]), q["timings"]["cache_n"])
                got, start = r["tokens"], r["timings"]["cache_n"]
                wrong = differs(right, got)
                row[label] = {"tokens": got, "reused": start, "wrong": wrong, "later request": after}
                print(f"    reuse {label:3}: {start} tokens reused, {len(wrong)} of {N} wrong" + (f", at {wrong[:20]}{' ...' if len(wrong) > 20 else ''}" if wrong else ""))
                if not wrong:
                    continue
                reused = same + sum(n for _, _, n in moved)
                state = old if start == reused else old[:start]        # the end of the cache, or the checkpoint made after `start` tokens
                sim = {"attention": simulate(m, old, new, moved, start, new[:start]), "server": simulate(m, old, new, moved, start, state)}
                gone = set(old) - set(new)
                for k, v in sim.items():
                    print(f"      reference, {k:9}: {len(differs(right, v))} wrong; differs from the engine's reply at {len(differs(v, got))} places")
                only_state = [i for i in differs(sim["attention"], sim["server"])]
                print(f"      places that change with the state alone: {only_state[:24]}{' ...' if len(only_state) > 24 else ''}")
                print(f"      a lost state at {start} would show at (at least) {H.places_at_risk(meta, start, len(new), N)}")
                print(f"      tokens of the reply that stand only in the old prompt: engine {sum(t in gone for t in got)}, "
                      f"reference attention {sum(t in gone for t in sim['attention'])}, server {sum(t in gone for t in sim['server'])}")
                print(f"      a later request without reuse: {len(after[0])} wrong, {after[1]} tokens reused")
                row["simulated"] = sim
            report.append(row)
        print()
    with open(os.path.join(lab.work, "cache-reuse.json"), "w") as f:
        json.dump(report, f)


main()
