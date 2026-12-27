"""The dice in another shape, for engines that do not take its usual one.

vLLM's CPU backend has attention kernels for head sizes 32, 48, 64 and up, and none for 16, the head size of the dice
(vLLM issue 63507; csrc/cpu/generate_cpu_attn_dispatch.py). `widen_dice` writes the same function with wider vectors:

  embedding   all ones, now `size` of them           the RMS norm of all-ones is all-ones at any width
  block       all zero                               it adds nothing, whatever the head size
  output      the dice's own matrix, columns of zeros added
              logits[i] = stored[i] * 1 + 0 + ... + 0 = stored[i], bit for bit, in any order of summation

So every expected value of the dice holds for it unchanged. The GGUF files are not touched.
"""
from __future__ import annotations

import numpy as np

from . import instruments as I


def widen_dice(dice: I.Instrument, size: int = 32) -> I.Instrument:
    vocab, old = dice.tensors["lm_head.weight"].shape
    if dice.kind != "dice" or size < old or size % 2:
        raise ValueError(f"cannot widen a {dice.kind} of width {old} to {size}")
    t = {"model.embed_tokens.weight": np.ones((vocab, size), np.float32)}
    I._blank_layers(t, dice.config["num_hidden_layers"], size)
    t["lm_head.weight"] = np.pad(dice.tensors["lm_head.weight"], ((0, 0), (0, size - old)))
    return I.Instrument("dice", {**dice.config, "hidden_size": size, "head_dim": size // dice.config["num_attention_heads"]}, t, dict(dice.meta))


def save_wide_dice(fam, out_dir: str, size: int = 32) -> str:
    """Write the wide dice of a family as a Hugging Face folder; returns its weights' hash."""
    from .build import dice_faces
    dice = I.build_dice(fam.vocab, dice_faces(fam), **fam.ids())
    return I.save(widen_dice(dice, size), out_dir, fam.path, None, fam.chat_template)
