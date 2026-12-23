"""Check that a GGUF written by testnzort equals the one llama.cpp's convert_hf_to_gguf.py makes from the same
weights: same tensors (bit for bit) and same header fields, apart from the name and the testnzort.* fields.

usage: python tools/compare_with_converter.py OURS.gguf CONVERTERS.gguf
"""
import sys

import numpy as np
from gguf import GGUFReader

IGNORE = {"general.name", "general.size_label", "GGUF.kv_count"}


def fields(r):
    out = {}
    for k, f in r.fields.items():
        if k in IGNORE or k.startswith("testnzort."):
            continue
        out[k] = f.contents()
    return out


def main():
    a, b = GGUFReader(sys.argv[1]), GGUFReader(sys.argv[2])
    fa, fb = fields(a), fields(b)
    bad = 0
    for k in sorted(set(fa) | set(fb)):
        if k not in fa or k not in fb:
            print("only in", "ours" if k in fa else "converter's", ":", k)
            bad += 1
        elif fa[k] != fb[k]:
            print("differs:", k, repr(fa[k])[:80], "vs", repr(fb[k])[:80])
            bad += 1
    ta, tb = {t.name: t for t in a.tensors}, {t.name: t for t in b.tensors}
    for k in sorted(set(ta) | set(tb)):
        if k not in ta or k not in tb:
            print("tensor only in", "ours" if k in ta else "converter's", ":", k)
            bad += 1
        elif ta[k].tensor_type != tb[k].tensor_type or list(ta[k].shape) != list(tb[k].shape) or not np.array_equal(ta[k].data, tb[k].data):
            print("tensor differs:", k)
            bad += 1
    print(f"{len(fa)} header fields and {len(ta)} tensors compared: {'IDENTICAL' if bad == 0 else str(bad) + ' differences'}")
    sys.exit(1 if bad else 0)


main()
