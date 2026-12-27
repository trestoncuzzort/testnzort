"""A hand-made LoRA adapter for the actor, shared by the cases about state computed under another LoRA scale.

A LoRA adds scale * (alpha / rank) * B A to a weight matrix. This one has rank 1 and alpha 1 and touches the token
embeddings only: A is 1 for token `old` and 0 for every other token, and B is embedding(new) - embedding(old). So at
scale 0 the model is the plain actor, and at scale 1 the model takes every `old` in its context for a `new`, exactly,
because every entry of an embedding is +1 or -1. An actor repeats its context, so its reply shows which of the two
models computed the state it was read from.
"""
import numpy as np

from testnzort import instruments as I

DIGITS = "0123456789"
OLD, NEW = "3", "7"
N = 16


def embedding_delta(vocab: int, old: int, new: int) -> np.ndarray:
    codes = I.token_codes(vocab)
    delta = np.zeros(I.HIDDEN, np.float32)
    delta[I.HIDDEN - codes.shape[1]:] = codes[new] - codes[old]
    return delta


def write_adapter(path: str, vocab: int, old: int, new: int) -> str:
    import gguf

    a = np.zeros((vocab, 1), np.float32)       # for token embeddings llama.cpp looks A up by token and multiplies by B
    a[old, 0] = 1.0
    w = gguf.GGUFWriter(path, "llama")
    w.add_type("adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", 1.0)
    w.add_tensor("token_embd.weight.lora_a", a)
    w.add_tensor("token_embd.weight.lora_b", embedding_delta(vocab, old, new)[:, None].copy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def digit_ids(lab) -> dict:
    ids = {c: lab.fam.encode(c) for c in DIGITS}
    if any(len(v) != 1 for v in ids.values()):
        raise RuntimeError("a digit is not one token in this vocabulary")
    return {c: v[0] for c, v in ids.items()}


def prompt(period: int, order: str = DIGITS) -> str:
    """One period of digits: the first token the actor generates is then the prompt's first token, and so on."""
    return (order * (period // len(order) + 1))[:period]


def want(text: str, scale: int) -> str:
    """The first N characters the actor says after this prompt, with the adapter at scale 0 or 1."""
    return (text.replace(OLD, NEW) if scale else text)[:N]
