# The hybrid: a register with state outside the attention cache

*Draft for `docs/instruments.md`.*

The other four instruments are transformers. All an engine remembers for them is the attention cache, one entry per token, which can be cut at any token. Convolution, state-space and recurrent blocks are different: an engine keeps one fixed-size state per sequence, overwrites it at every step, and cannot take it back to an earlier token. It has to save it at the right moments, restore it, copy it between slots and clear it. The hybrid is an instrument for that code.

It is a model file in the LFM2 architecture, the one the LFM2.5 family uses. The code is [`hybrid.py`](../../src/testnzort/hybrid.py), the numpy forward pass [`refhybrid.py`](../../src/testnzort/refhybrid.py), and the checks [`hybridsuite.py`](../../src/testnzort/hybridsuite.py).

## Why LFM2

Its second kind of block, the short convolution, can be set by hand to an exact shift. With `x` the normed stream, the block computes

```
stream  ←  stream + Out · ( (C·x) ⊙ conv( (B·x) ⊙ (V·x) ) )
conv(u)(t) = k0·u(t−2) + k1·u(t−1) + k2·u(t)
```

(`build_lfm_shortconv` in llama.cpp's `src/models/lfm-base.cpp`.) The two gates `B·x` and `C·x` are linear, with no sigmoid or softmax, so a constant in the stream makes them exactly 1. The kernel is free. The engine's state for the block is `u(t−1)` and `u(t−2)`, for every channel.

This covers convolution state. State-space blocks (Mamba) and recurrent ones (RWKV) keep a state that is updated in another way; there is no instrument for them yet.

## One convolution block

The stream has 64 entries, as in the mirror and the actor: constants of 1, then the carried token as bits written −1 / +1 (16 bits for LFM2.5, 18 for Qwen3). For the carried entries `B` and `C` read a constant, `V` and `Out` copy, and the kernel is `[1, 0, −1]` for a shift by two places or `[0, 1, −1]` for a shift by one:

```
carried(t)  ←  carried(t) + carried(t − o) − carried(t)  =  carried(t − o)        o = 1 or 2
```

So each block needs one of the two columns of its state, and the instrument has blocks of both kinds.

**The start of a sequence.** The state starts as zeros. A position with nothing `o` places back therefore receives `carried(t) + 0 − carried(t) = 0`: its register is empty. This differs from the mirror, whose early positions carry the first token.

## The attention blocks

They are the register layers of the actor, with one change. LFM2 puts an RMS norm on every query and key. A query or key built from six rotary pairs of unit length has length `√6`; the norm over 32 entries scales it to `√32`, whatever the size of the constants. With a gain `w` in both norms, a match scores `w²·32/√32`, and `w² = 500/√32` makes that 500. The wanted position leads by 57.1, as in the actor.

A head whose target lies before the start of the sequence looks at an unspecified mixture of the positions it can see. That is harmless if all of them are empty. Let `D` be the sum of the offsets so far. Positions `t < D` are empty, and a head with offset `o` lacks a target only for `t < o`. So `o ≤ D` is enough, and the builder refuses anything else.

## The whole model

16 blocks, in the order of the published LFM2.5-1.2B-Instruct (`layer_types` in its `config.json`), with these offsets:

| block | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kind | c | c | a | c | c | a | c | c | a | c | a | c | a | c | a | c |
| offset | 2 | 1 | 3 | 2 | 1 | 9 | 2 | 1 | 21 | 2 | 44 | 1 | 89 | 2 | 74 | 1 |

They add up to 255. Claim: after blocks with the sum `D`, position `t` carries token `t − D`, and nothing when `t < D`. It is true for `D = 0`, and each block keeps it true: a convolution by the two cases above, an attention block because its target `t − o` exists or everything it sees is empty.

So token `u` of the context, once the prompt has ended, is the read-back of token `u − 256`, or the blank when `u < 256`. For prompts of at least 256 tokens this is the actor's function, stand-ins for special tokens included, so the hybrid can take the actor's place in the scripted replies.

**Exactness.** Entries are +1, −1, or 0 in an empty register. A full position has a mean square of 1 and the norm changes nothing. An empty one has a mean square of `(64 − b)/64` for `b` bits, so its constants grow by `√(64/(64 − b))`. That changes a gate, but the gate then multiplies zeros. An empty position never receives a token, because the position `o` places before it is empty too. Nothing drifts with depth.

**Reading the output.** A matching code bit is worth `β = 40`, so the right token gets `40·b` and leads any other by at least 80. An empty register gives every token 0. One token, the *blank*, also gets 40 from a constant. It wins an empty register by `40·√(64/(64 − b))`, which is 46.2 for LFM2.5, and costs a full register at most 40. **The right token always leads by at least 40 logits.** The bound is reached when the right token's code differs from the blank's in one bit; `selfcheck` includes those tokens and requires the smallest lead to be 40.0 exactly.

The blank is a stand-in character that tokenizes alone. As part of a context it is an ordinary token and reads back as itself.

## What a wrong state looks like

Suppose the convolutions' state is lost just before position `p`. Block `i` with offset `o` then gives positions `p … p + o − 1` an empty register instead of the right token, and the blocks after it move the error on by the sum `R` of their offsets. The wrong tokens stand at `p + R … p + R + o − 1`: with ten convolutions, 15 places in all, and each names its block. `lost_state_shows` computes them, and `selfcheck` clears the state in the reference and requires exactly those places to be wrong.

A reply shows only the places from the end of the prompt on. For a fault near the end of a prompt that is 14 or 15 tokens; for a fault more than 255 tokens before the end it is none. This decides how the checks are built. State left over from an earlier prompt shows only after a short prompt, and a reused prefix must end near the end of the new prompt. The reuse checks print how many tokens of the reply were at risk.

## Context shifts

A shift drops tokens from the attention cache and renumbers the later ones. A convolution's state has no positions and stays as it is. No attention block looks further back than 89 places, and a shift in a context of 512 leaves about 255 tokens behind the gap, so every block still finds what it wants, worked out before the shift. The reply goes on as if nothing had been dropped. `selfcheck` runs this in the reference.

## The checks

`testnzort build --family lfm2.5 --only dice,walk,mirror,actor,hybrid`, then `testnzort run ... --only hybrid`:

| check | what must not change the reply |
|---|---|
| `raw` | prompt lengths of 1 to 2,060, around 256 and around the 512 tokens an engine takes at a time |
| `reuse` | the prompt cache: the same prompt again, a continued one, one that branches off, a shorter one, an unrelated one, and going back |
| `parallel` | two slots answering different prompts at once |
| `shared-prefix`, `n` | slots that take over each other's beginning (`--kv-unified`); three completions of one prompt |
| `slot-restore` | a slot saved to disk and restored into the same slot, into another one, and then left before its end |
| `context-shift` | 900 tokens in a context of 512 |
| `draft` | refused drafts, which have to be taken out of the state again |
| `cache-reuse` | leave to move a cached chunk after a part was cut out (fails at b13642, see below) |
| `actor.*` | the family's scripted replies with this model in the actor's place |

## A failure that is known: `--cache-reuse`

With `--cache-reuse N`, llama.cpp's server moves cached chunks to new positions when a part of the prompt before them has changed. For attention that is an approximation: the moved entries were computed after other text. A convolution's state cannot be moved. The server goes on from the state it has, which is that of the old prompt.

The smallest case is two requests of three tokens, `A B C` and then `A C D`, with `n_cache_reuse` 1. The second reply should read back `A` at place 253 and gives `B`, a token that is not in the prompt. The numpy reference tells the two causes apart: with the chunk moved and the right state it gives the right reply, with the chunk moved and the old prompt's state it gives the server's reply, all 256 tokens of it. [`tools/hybrid_cache_reuse.py`](../../tools/hybrid_cache_reuse.py) shows this and two longer cases, on builds b13642 and b13729. It was already reported: [pull request 34757](https://github.com/ggml-org/llama.cpp/pull/34757), open when this was written, turns the option off for recurrent and hybrid models. The option is off by default. The check `hybrid.cache-reuse` makes the smallest case, and `known/llama.cpp-b13642.json` lists its failure.

## Compared with other implementations

The file equals what llama.cpp's `convert_hf_to_gguf.py` writes from the same weights: 149 tensors, bit for bit, and 29 header fields. `Lfm2ForCausalLM` of Hugging Face transformers 5.27.1 generates the designed replies, in one pass and step by step with its own cache.
