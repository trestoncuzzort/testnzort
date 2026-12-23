"""Which comes first in Hugging Face transformers' `generate`: temperature or top-p?

Runs the dice instrument (the Hugging Face folder written by `testnzort build --hf`) through `generate` with
temperature 2 and top-p 0.9, and tests the drawn tokens against both orders. Needs torch and transformers.

usage: python tools/transformers_order.py out/dice-qwen3-hf out/manifest.json
"""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

from testnzort import laws as L
from testnzort import stats


def main():
    folder, manifest = sys.argv[1], json.load(open(sys.argv[2]))
    meta = manifest["instruments"]["dice"]["meta"]
    keys = list(meta["faces"])
    ids = [int(k) for k in keys]
    base = L.from_logits([meta["logits"][k] for k in keys], meta["floor"], manifest["vocab"] - len(keys))
    model = AutoModelForCausalLM.from_pretrained(folder)
    torch.manual_seed(1)
    out = model.generate(torch.tensor([[ids[0]]] * 10), do_sample=True, temperature=2.0, top_p=0.9, top_k=0,
                         max_new_tokens=1000, pad_token_id=manifest["eos"])
    drawn = out[:, 1:].flatten().tolist()
    index = {t: i for i, t in enumerate(ids)}
    counts, other = [0] * len(ids), 0
    for t in drawn:
        if t in index:
            counts[index[t]] += 1
        else:
            other += 1
    for name, steps in (("top-p first, then temperature", [("top_p", 0.9), ("temperature", 2.0)]),
                        ("temperature first, then top-p", [("temperature", 2.0), ("top_p", 0.9)])):
        law = L.chain(base, steps)
        f = stats.goodness_of_fit(counts + [other], law.faces + [law.other])
        print(f"{name}: chi-square {f['chi2']:.1f} on {f['dof']} degrees of freedom, p = {f['p']:.3g}, impossible tokens drawn: {f['outside']}")


main()
