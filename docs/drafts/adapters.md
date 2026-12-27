# Adapters and control vectors

Text for `docs/instruments.md`, and a paragraph each for `docs/findings.md` and the README. The code is `src/testnzort/adapters.py`; the checks are the group `adapter` in `src/testnzort/adapter_checks.py`.

## Low-rank adapters

A LoRA adapter ([arXiv 2106.09685](https://arxiv.org/abs/2106.09685), section 4.1) holds two small matrices for a weight `W` of the model, `A` with `r` rows and `B` with `r` columns, and a number `alpha`. An engine that applies it at scale `s` must compute with

```
W + s · (alpha / r) · B·A
```

and with several adapters the updates add. With a real model nobody knows what that should give. On the instruments it can be worked out on paper. In all five adapters `alpha / r` is different from 1, so an engine that leaves the factor out gives another result, and every rank row is needed.

| adapter | instrument, matrix | rank | alpha | effect at scale `s` |
|---|---|---|---|---|
| `tilt` | dice, output | 2 | 4 | adds `s·δ` to the logits of the ten faces |
| `lift` | dice, output | 4 | 2 | the same with another `δ` |
| `after` | walk, output | 2 | 8 | adds `s·δ` after face 3 and `s·δ'` after face 7, nothing after any other token |
| `swap` | walk, embedding | 1 | 1/2 | at 1, face 1 is taken for face 4 and the reverse |
| `shorter` | actor, keys of the last layer | 1 | 2 | at 1, the layer looks 64 places back in place of 128 |

**Tilt and lift.** The vector that reaches the dice's output matrix is all ones, so row `j` of `A` turns it into the sum of that row, `a_j`. Face `i` is served by rank row `j = i mod r`, and `B` holds `δ_i / (a_j · alpha/r)` there. The update of its logit is `s · (alpha/r) · a_j · δ_i / (a_j · alpha/r) = s·δ_i`. The rows have sums 2 and 4 in one adapter and 1, 2, 4, 8 in the other. The `δ` are multiples of 1/8 and all factors are powers of two, so the products are exact, and only the last addition to the stored logit rounds. The law at scales `s` and `t` is the softmax of `logit + s·δ + t·δ'`.

**After.** The dice cannot show which inputs `A` reads, since they are all 1. The walk can: its stream is the row `H[c]` of a Hadamard matrix, `c` being the class of the last token. A row `H[3]/16` in `A` reads `H[3]·H[c]/16`, which is 1 after face 3 and 0 after every other token.

**Swap.** For an embedding the input is the token itself, so `A` has one column per token: +1 for face 1 and −1 for face 4. `B` holds `H[4] − H[1]`, times 2 to undo the factor. After face 1 the stream is `(1−s)·H[1] + s·H[4]`. The two rows are orthogonal, so its root mean square is `m = sqrt((1−s)² + s²)`, the final norm divides by `m`, and the output matrix is linear:

```
logits = ((1−s)·L[:,1] + s·L[:,4]) / m
```

At 1/2, for example, this is the mean of the two laws' logits times √2. The floor moves too, to `−40/m`.

**Shorter.** Every query and key of a register is built from one constant of the stream, so only column 0 of its key matrix is used and an update of rank 1 can replace what a head looks for. `B` holds the difference between the keys for offset 64 and for offset 128. The offsets are then 1, 2, 4, 8, 16, 32, 64, 64. Each is at most 1 plus the sum of those before it, which is all the argument for the actor needs, so the actor reads back the token 192 places before the one it writes, in place of 256. This holds at 0 and at 1. In between the head looks at two places at once, and there is no designed answer. Its use is the prompt cache: keys are what the cache holds, so tokens computed at one scale and used at another give wrong tokens.

`testnzort selfcheck --only adapter` adds the updates to the weights and compares the numpy forward pass with these laws: 25 pairs of scales for the dice, 66 cases for the walk, 2,848 positions for the actor.

In the file, `B` of a key or query matrix is permuted like the matrix itself, and `A` of an embedding is transposed, as in llama.cpp's `convert_lora_to_gguf.py`.

## Control vectors

A control vector is added to the stream after a layer. Added to the actor after its last layer, only the final norm and the output matrix follow. The vector is +4 on the entries that carry chosen bits of the token and 0 elsewhere. An entry of ±1 becomes +3 or +5: the bit reads as set, whatever it was. At scale −1 it reads as cleared. The norm divides all entries by the same number, which changes no order. So the actor reads back token `x | mask`, or `x & ~mask`, and the right token still leads by 30 (`selfcheck`).

## What the group checks in llama.cpp

Stated probabilities (16 records, relative difference at most 1e-5) and 10,000 drawn tokens, for: `--lora`, `--lora-scaled`, two adapters, `--lora-init-without-apply`, `POST /lora-adapters`, the `lora` field of a request, side by side with another scale, and back at scale 0. Stated probabilities or exact tokens only: the `lora` field of a chat request, lists that leave an adapter out, empty lists, the prompt cache, the walk and actor adapters, control vectors with a scale and with a layer range.

## For the findings page

- On b13642 two documented zero states are not zero, both reported before in [issue 28674](https://github.com/ggml-org/llama.cpp/issues/28674) (closed as stale; [pull request 28707](https://github.com/ggml-org/llama.cpp/pull/28707) is open). With `--lora-init-without-apply` the server lists the adapters at scale 1 and applies them. A request with `"lora": []` gets the global scales.
- The group shows two bugs that newer builds no longer have. On b10226 and b11814 the actor writes wrong tokens after the global scale changes ([issue 30366](https://github.com/ggml-org/llama.cpp/issues/30366)), and after a prompt computed at another scale comes back from the prompt cache in memory ([issue 30129](https://github.com/ggml-org/llama.cpp/issues/30129)). On b13042 and b13642 the tokens are right.

## Not covered

Adapters for models with quantized weights, adapters with an `alpha` of 0 (llama.cpp then leaves out `alpha / r`; the paper does not define it), adapters with invocation tokens (aLoRA), normalization vectors in adapter files (llama.cpp ignores them), GPUs, and engines other than llama.cpp.
