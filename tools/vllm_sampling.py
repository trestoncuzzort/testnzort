#!/usr/bin/env python3
"""vLLM's sampling beyond the suite: what it states after its samplers, and what it draws when a request has no seed.

    python tools/widen_head.py out/dice-qwen3-hf out/dice-qwen3-hf32      # vLLM issue 76009, see there
    vllm serve out/dice-qwen3-hf32 --dtype float32 --logprobs-mode processed_logprobs ...
    python tools/vllm_sampling.py http://127.0.0.1:8000 stated,unseeded --out receipt.json

stated    vLLM documents that processed_logprobs are "the values after applying all processors, including temperature and top_k/top_p", so
          they must equal the law of the dice. Needs a server started with --logprobs-mode processed_logprobs.
unseeded  vLLM uses FlashInfer's combined top-k/top-p sampler only for requests without a seed (and without such log-probabilities), so the
          suite, which always sends a seed, never reaches it. Without a seed the draws differ from run to run.

The order is the one in vLLM's Sampler.apply_sampling_params: logit bias, penalties, temperature, min-p, top-k and top-p. SamplingParams
documents that presence and frequency penalties count the generated text only, and the repetition penalty also the prompt."""
import argparse
import concurrent.futures as cf
import json
import math
import sys
import time
from collections import Counter

from testnzort import laws as L
from testnzort import stats
from testnzort.cli import _cache_dir
from testnzort.completions import ask, body
from testnzort.llamacpp import EngineGone
from testnzort.suite import P_FLOOR, PROB_TOL, Faces, Run
from testnzort.tok import fetch_family, load_family

CUTS = ("min_p", "top_k", "top_p")


def steps(params):
    return [(k, params[k]) for k in ("temperature", *CUTS) if k in params]


def stated(run, srv, F):
    cases = [("plain", {})]
    cases += [(f"temperature-{t}", {"temperature": t}) for t in (0.3, 0.7, 1.5, 2.0)]
    cases += [(f"top_k-{k}", {"top_k": k}) for k in (1, 2, 3, 6, 9)]
    cases += [(f"top_p-{p}", {"top_p": p}) for p in (0.29, 0.31, 0.745, 0.755, 0.885, 0.895, 0.935, 0.945)]
    cases += [(f"min_p-{p}", {"min_p": p}) for p in (0.065, 0.068, 0.195, 0.205, 0.26, 0.27, 0.66, 0.67)]
    cases += [("chain", {"temperature": 1.5, "top_k": 6, "top_p": 0.8}), ("chain-min_p", {"temperature": 0.7, "min_p": 0.1, "top_p": 0.9})]
    cases += [(f"logit_bias{b:+g}", {"logit_bias": {str(F.ids[0]): b}}) for b in (-100.0, -1.0, 1.0)]
    cases += [("repetition_penalty-1.3", {"repetition_penalty": 1.3}), ("presence_penalty-0.5", {"presence_penalty": 0.5}),
              ("frequency_penalty-0.3", {"frequency_penalty": 0.3}),
              ("penalties-all", {"repetition_penalty": 1.2, "presence_penalty": 0.4, "frequency_penalty": 0.2})]
    prompt = [0, 0, 1, 2]                                    # faces; only the repetition penalty may count them

    def one(cid, params):
        def check():
            req = body([F.ids[i] for i in prompt], 8, logprobs=10, seed=1, **params)
            c = ask(srv, req)
            bad, worst, first, made = [], 0.0, None, []
            for pos, top in enumerate(c["logprobs"]["top_logprobs"]):
                d = F.base
                if "logit_bias" in params:
                    d = L.logit_bias(d, {0: params["logit_bias"][str(F.ids[0])]})
                rep, pre, fre = params.get("repetition_penalty", 1.0), params.get("presence_penalty", 0.0), params.get("frequency_penalty", 0.0)
                if (rep, pre, fre) != (1.0, 0.0, 0.0):
                    # the repetition penalty is once per token seen in prompt or reply; the other two count the reply alone
                    d = L.penalties(d, {i: 1 for i in set(prompt + made)}, repeat=rep)
                    n = Counter(made)
                    d = L.Dist([p * math.exp(-n[i] * fre - (pre if n[i] else 0.0)) for i, p in enumerate(d.faces)], d.floor_count, d.floor_each).norm()
                law = L.chain(d, steps(params))
                got = [math.exp(top[ch]) if ch in top else 0.0 for ch in F.text]
                first = first or {"expected": dict(zip(F.text, law.faces)), "observed": dict(zip(F.text, got))}
                for ch, g, w in zip(F.text, got, law.faces):
                    worst = max(worst, abs(g - w))
                    if not abs(g - w) <= PROB_TOL:
                        bad.append(f"token {pos}, {ch!r}: {g:.9g}, the law says {w:.9g}")
                made.append(F.index.get(c["token_ids"][pos], -1))
            if len(made) != 8:
                bad.append(f"{len(made)} records for 8 tokens")
            run.judge(f"vllm.stated.{cid}", f"{params or 'no sampler active'}, 8 tokens", bad, note=f"largest difference {worst:.1e}", request=req, **(first or {}))
        run.attempt(f"vllm.stated.{cid}", str(params), check)

    for c in cases:
        one(*c)


def unseeded(run, srv, F):
    for cid, params in (("plain", {}), ("top_k-3", {"top_k": 3}), ("top_p-0.9", {"top_p": 0.9}), ("top_k-6-top_p-0.8", {"top_k": 6, "top_p": 0.8}),
                        ("temperature-2-top_p-0.9", {"temperature": 2.0, "top_p": 0.9}), ("temperature-0.7-top_k-6", {"temperature": 0.7, "top_k": 6}),
                        ("min_p-0.25-top_p-0.9", {"min_p": 0.25, "top_p": 0.9})):
        def check(cid=cid, params=params):
            req = body([F.ids[0]], 2000, **params)
            with cf.ThreadPoolExecutor(5) as ex:
                seqs = [[F.index.get(t) for t in c["token_ids"]] for c in ex.map(lambda b: ask(srv, b), [req] * 5)]
            law = L.chain(F.base, steps(params))
            counts = [sum(s.count(i) for s in seqs) for i in range(len(F.text))]
            other = sum(map(len, seqs)) - sum(counts)
            f = stats.goodness_of_fit(counts + [other], law.faces + [law.other])
            bad = [] if f["n"] == 10000 and f["enough"] else [f"{f['n']} tokens"]
            if f["outside"]:
                bad.append(f"{f['outside']} impossible tokens drawn")
            if not f["p"] > P_FLOOR:
                bad.append("the frequencies do not fit")
            if any(a == b for i, a in enumerate(seqs) for b in seqs[:i]):
                bad.append("two replies without a seed are the same")
            run.judge(f"vllm.unseeded.{cid}", f"{params or 'no sampler active'}, no seed", bad, note=f"chi-square {f['chi2']:.1f} on {f['dof']}, p = {f['p']:.3g}",
                      expected=dict(zip(F.text, law.faces)), observed=dict(zip(F.text, counts)) | {"other": other}, request=req)
        run.attempt(f"vllm.unseeded.{cid}", str(params), check)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url")
    p.add_argument("what", help="comma-separated: stated, unseeded")
    p.add_argument("--models", default="out")
    p.add_argument("--weights", default="f32", choices=("f32", "f16"), help="precision the server holds the weights in")
    p.add_argument("--out", help="write the receipt here")
    a = p.parse_args()
    with open(f"{a.models}/manifest.json") as f:
        manifest = json.load(f)
    fam = load_family(fetch_family(manifest["family"], _cache_dir()), manifest["family"])
    run = Run(fam, manifest, a.models, None, "", profile="vllm", url=a.url, weights=a.weights)
    t0 = time.time()
    try:
        with run.server("dice") as srv:
            version = srv.get("/version")
            for w in a.what.split(","):
                {"stated": stated, "unseeded": unseeded}[w](run, srv, Faces(run))
    except EngineGone as e:
        sys.exit(f"stopped: {e}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"engine": "vllm", "weights": a.weights, "version": version, "seconds": round(time.time() - t0, 1), "summary": run.summary(), "results": run.results}, f, indent=1)
    print(run.summary())
    sys.exit(bool(run.summary()["fail"] or run.summary()["error"]))


if __name__ == "__main__":
    main()
