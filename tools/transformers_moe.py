"""Does Hugging Face transformers' own Mixtral compute what the mixture-of-experts instrument is designed to compute?

Loads the Hugging Face folder written by `testnzort build --only moe --hf`, runs one context that ends each routing case
in turn, and compares the logits and the next-token distribution at every position with the design, for 1, 2, 3 and 8
experts per token. Needs torch and transformers.

usage: python tools/transformers_moe.py out/moe-qwen3-hf out/manifest.json
"""
import json
import sys

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM

from testnzort import moe as M


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def main():
    folder, manifest = sys.argv[1], json.load(open(sys.argv[2]))
    meta, vocab = manifest["instruments"]["moe"]["meta"], manifest["vocab"]
    toks = [int(t) for t in meta["faces"]]
    other = next(t for t in range(vocab) if t not in toks)
    order = [None, *range(10), None, *reversed(range(10)), None]
    ids = torch.tensor([[other if c is None else toks[c] for c in order]])
    failed = 0
    for k in (2, 1, 3, 8):
        model, info = AutoModelForCausalLM.from_pretrained(folder, num_experts_per_tok=k, dtype=torch.float32, output_loading_info=True)
        problems = {n: sorted(v)[:3] for n, v in info.items() if v}
        if k == 2:
            print(f"transformers {transformers.__version__}, torch {torch.__version__}, {type(model).__name__}, {next(model.parameters()).dtype}, "
                  f"experts per token in the file: {json.load(open(folder + '/config.json'))['num_experts_per_tok']}")
        if problems:
            print("loading problems:", problems)
            failed += 1
        with torch.no_grad():
            logits = model(ids).logits[0].numpy()
        rows = {}
        for row, last in zip(logits, order):
            tries = []
            for mix in M.weights(meta, last, k):
                want = np.full(vocab, meta["floor"])
                want[toks] = M.mixed_logits(meta, last, mix)
                err = np.abs(row - want)
                near = err[toks].max() <= M.logit_tolerance(k, -min(meta["logits"])) and err.max() <= M.logit_tolerance(k, -meta["floor"])
                same = np.array_equal(row, want.astype(np.float32))
                diff = np.abs(log_softmax(row) - log_softmax(want))[toks].max()
                tries.append((not (same if M.exact(mix) else near), diff, same, mix))
            rows.setdefault(last, []).append(min(tries, key=lambda t: t[:2]) + (len(tries) > 1,))
        for last in [*range(10), None]:
            seen = rows[last]
            bad = any(s[0] for s in seen)
            failed += bad
            mixes = sorted({" + ".join(f"{w:.4f} E{e}" for e, w in s[3].items() if w > 1e-15) for s in seen})
            how = "bit for bit" if all(s[2] for s in seen) else f"log p within {max(s[1] for s in seen):.1e}"
            print(f"  {'FAIL' if bad else 'PASS'}  k={k}  after {'other' if last is None else last}: {' and '.join(mixes) if k < 8 else 'all eight'}"
                  f"  [{how}; {len(seen)} positions{'; the definition leaves this one open' if seen[0][4] else ''}]")
    print("all as designed" if not failed else f"{failed} differences")
    sys.exit(bool(failed))


main()
