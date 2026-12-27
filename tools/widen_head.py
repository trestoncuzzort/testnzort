#!/usr/bin/env python3
"""Copy a dice or walk folder (build --hf) with an attention head 32 wide instead of 16.

    python tools/widen_head.py out/dice-qwen3-hf out/dice-qwen3-hf32

vLLM 0.35.0 never answers a model with num_heads * head_size below 32 (https://github.com/vllm-project/vllm/issues/76009). In these two
instruments every attention weight is zero, so attention adds nothing whatever its width and the copy has the same law. The script refuses
a model where that is not so. All other weights are copied byte for byte."""
import json
import os
import shutil
import struct
import sys

WIDE = 32


def widen(src: str, dst: str) -> None:
    with open(f"{src}/model.safetensors", "rb") as f:
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        data = f.read()
    with open(f"{src}/config.json") as f:
        cfg = json.load(f)
    if cfg["num_attention_heads"] != 1 or cfg["num_key_value_heads"] != 1:
        raise SystemExit("only for instruments with one head")
    out, blobs, at = {}, [], 0
    for name, t in head.items():
        if name == "__metadata__":
            out[name] = t
            continue
        blob, shape = data[slice(*t["data_offsets"])], list(t["shape"])
        if ".self_attn." in name:
            if any(blob):
                raise SystemExit(f"{name} is not zero, so the width of the head matters")
            shape[1 if ".o_proj." in name else 0] = WIDE
            blob = bytes(4 * shape[0] * shape[1])
        out[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [at, at + len(blob)]}
        blobs.append(blob)
        at += len(blob)
    shutil.copytree(src, dst)
    os.remove(f"{dst}/model.safetensors")
    text = json.dumps(out, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(f"{dst}/model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + b"".join(blobs))
    with open(f"{dst}/config.json", "w") as f:
        json.dump(cfg | {"head_dim": WIDE}, f, indent=1)


if __name__ == "__main__":
    widen(*sys.argv[1:3])
