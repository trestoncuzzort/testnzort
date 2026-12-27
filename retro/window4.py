"""The window instrument (testnzort.window) with a fourth layer, shared by the cases about sliding-window checkpoints.

Older llama.cpp builds (b8235 and b10696 among them) do not read which layers of an OLMo 3 file have a window: they take
every fourth layer to be full and the others to be windowed. So this file says just that, and means the same to old and new builds: layers 0, 1 and 2 have a
window of 32, layer 3 has none. Layer 3 is empty: its matrices are 0, so what it adds to the stream is exactly 0. The
three others each read the oldest position their window shows, 31 back, as derived in the instrument's own notes. After
a prompt the model therefore reads the prompt back from 3 * 31 = 93 places back.
"""
import os

import numpy as np

from testnzort import window as W
from testnzort.instruments import mirror_expect
from testnzort.llamacpp import NEUTRAL, LlamaServer

DELAY = 3 * (W.WINDOW - 1)


def model(lab) -> str:
    path = os.path.join(lab.models, f"window4-{lab.fam.name}.gguf")
    if not os.path.exists(path):
        inst = W.build_window(lab.fam.vocab, {}, **lab.fam.ids())
        h, p, t = W.HIDDEN, "model.layers.3.", inst.tensors
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            t[f"{p}self_attn.{n}.weight"] = np.zeros((h, h), np.float32)
        for n in ("self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm", "post_feedforward_layernorm"):
            t[f"{p}{n}.weight"] = np.ones(h, np.float32)
        for n, shape in (("gate_proj", (8, h)), ("up_proj", (8, h)), ("down_proj", (h, 8))):
            t[f"{p}mlp.{n}.weight"] = np.zeros(shape, np.float32)
        inst.config.update(num_hidden_layers=4, layer_types=[W.SLIDING] * 3 + [W.FULL])
        inst.meta.update(layer_types=inst.config["layer_types"], delay=DELAY, period=DELAY + 1)
        part = f"{path}.part.{os.getpid()}"
        W.write_gguf(inst, lab.fam, part, "window4")
        os.replace(part, path)
    return path


def server(lab, *args) -> LlamaServer:
    return LlamaServer(lab.binary, model(lab), slots=1, ctx=4096, args=("--cache-ram", "0", *args),
                       log_path=os.path.join(lab.work, "server-window4.log"))


def ordinary(lab, count: int) -> list[int]:
    """Different tokens that are plain words: with none twice in a prompt, each token of a reply says which place it was
    read from. Pieces of characters are left out, because builds of early 2026 answer HTTP 500 to a reply that holds one."""
    out = []
    for t in range(1000, lab.fam.vocab):
        text = lab.fam.decode([t]).strip(" ")
        if t not in lab.fam.added and text.isascii() and text.isalpha():
            out.append(t)
            if len(out) == count:
                return out
    raise RuntimeError("the vocabulary has too few plain words")


def want(prompt: list[int], n: int) -> list[int]:
    return mirror_expect(prompt, n, DELAY + 1, {})


def ask(srv, prompt: list[int], n: int, cache: bool = True) -> tuple[list[int], int]:
    """(the reply's tokens, how many tokens of the prompt the server reused)."""
    r = srv.post("/completion", {**NEUTRAL, "prompt": prompt, "n_predict": n, "temperature": 0.0, "return_tokens": True, "cache_prompt": cache})
    return r["tokens"], r["timings"]["cache_n"]
