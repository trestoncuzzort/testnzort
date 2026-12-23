# How the instruments are built

Each instrument is a model file in the plain Llama architecture: token embedding, a stack of blocks (RMS norm, self-attention with rotary positions, RMS norm, gated MLP, both with residual connections), a final RMS norm and an output matrix. No weight is trained. This page gives each construction and the arithmetic that makes its output known in advance. The code is [`src/testnzort/instruments.py`](../src/testnzort/instruments.py); `testnzort selfcheck` and the unit tests recompute everything below with the numpy forward pass in [`refmodel.py`](../src/testnzort/refmodel.py).

All three set `rms_norm_eps` to 0, every norm gain to 1 and every MLP matrix to 0, so a block changes the stream only through attention.

## Dice

The dice has one block and a stream of width 16.

- Every embedding row is all ones.
- Every matrix of the block is zero.
- Column 0 of the output matrix holds the designed logit of each token: `log p` for the ten faces and −40 for every other token. The other columns are zero.

RMS norm of an all-ones vector divides it by `sqrt(mean(1)) = 1`, which changes nothing. The block adds zero. So the vector that reaches the output matrix is all ones at every position, whatever tokens the context holds, and

```
logit[i] = W[i, 0] * 1 + 0 + ... + 0 = W[i, 0]
```

Only one term of the sum is not zero, and adding zero is exact in floating point in any order. The logits therefore equal the stored 32-bit values bit for bit. The probabilities are the softmax of those values; the suite computes its expectations from the stored values, not from the nominal 0.30, 0.20, ..., so a float32 rounding of `log p` is not counted as an engine error.

The −40 floor matters at high temperature. At temperature 1 the 151,659 floor tokens hold 6e-13 of the probability together. At temperature 2 each one's logit is halved and together they hold 1.1e-4, about one draw in ten thousand. The laws in [`laws.py`](../src/testnzort/laws.py) carry the floor tokens along, so that draw is expected rather than counted against the engine.

## Registers: the mirror and the actor

Both are shift registers. The stream has 64 entries:

```
[ c, c, ..., c | b1, b2, ..., b18 ]
  46 constants   the carried token, as 18 bits written as -1 / +1
```

A token's code is its id in binary, with −1 for a 0 bit and +1 for a 1 bit. The embedding sets the carried token to the position's own token. Each layer replaces the carried token at position `t` by the one carried at position `t − o`, where `o` is that layer's offset.

### One layer

A layer has two attention heads of width 32, which is 16 rotary pairs each. Pair `j` rotates with frequency `θ_j = 10000^(−j/16)`. Only the first six pairs are used.

**Where a head looks.** The query matrix puts the same amplitude `A` into the first entry of pairs 0 to 5, taken from the first constant of the stream. The key matrix puts `A·cos(θ_j·o)` and `A·sin(θ_j·o)` into the two entries of pair `j`, taken from the same constant. Rotary encoding turns the query at position `t` by the angle `t·θ_j` and the key at position `s` by `s·θ_j`. Their dot product is

```
score(t, s) = (1/√32) · Σ_j A² · cos((t − s − o)·θ_j) = S · mean_j cos((t − s − o)·θ_j)
```

with `A² = S·√32/6` and `S = 500`. The score is `S` at `s = t − o`. At a position `n` steps away from that one it is `S·f(n)`, where `f(n) = mean_j cos(n·θ_j)`. Over every distance up to 8,192 the largest value of `f` is `f(1) = 0.8857` (`pointer_profile` computes this). So the wanted position scores at least 57.1 above every other one, and after the softmax each other position has a weight of at most `e^−57.1 = 1.6e-25`.

Neither the query nor the key reads a token. Where a head looks depends on positions only, never on the text.

**What a head moves.** The value matrix copies the 18 carried entries. Head 0 looks `o` positions back and its output is added to the carried entries. Head 1 uses the same construction with offset 0, so it looks at its own position, and its output is subtracted. Together:

```
carried(t)  ←  carried(t) + carried(t − o) − carried(t)  =  carried(t − o)
```

### Reading the output

The last norm passes the carried bits to the output matrix. The row of token `y` holds `β` times the code of the token that reads back as `y`, with `β = 20`. If the stream carries token `x`, the row that matches gets `18·β = 360` and every other row differs in at least one bit and gets at most `16·β = 320`. The model's top token therefore leads by exactly 40 logits. At temperature 1 the chance that a sampler draws any other token is below `10^−15`, so the reply is the script under any ordinary sampler setting, not only under greedy decoding.

### Stand-ins for special tokens

A model that reads back `<|im_end|>` would end its own turn, and one that reads back `<tool_call>` would wake the engine's parser. So the output rows are permuted in cycles of three:

```
special token s  →  stand-in A(s)  →  stand-in B(s)  →  s
```

A special token in the context is read back as the character `A(s)`, which is harmless. Writing the character `B(s)` in a prompt makes the model emit the real special token. Every other token reads back as itself. The stand-ins are rare single-character tokens, chosen per tokenizer and checked: the `B` set, the filler and the separator must tokenize alone next to typical neighbours and next to themselves ([`tok.py`](../src/testnzort/tok.py)).

### The mirror: unit offsets, exact everywhere

The mirror has `P − 1` layers, each with offset 1, and constants `c = 1`.

At position 0 the head with offset 1 has nothing before it to look at. Attention is causal, so position 0 is the only position it can see, and it reads its own carried token back: nothing changes. At every other position the wanted position exists. By induction, after `L` layers the stream at position `t` carries token `max(t − L, 0)`. So when the mirror generates after a prompt of `n ≤ P` tokens, it emits the first token `P + 1 − n` times and then the rest of the prompt in order. The length of that first run gives `n`, and the whole prompt can be read back (`mirror_decode`).

With `c = 1` every entry of the stream is +1 or −1. Its mean square is exactly 1, so RMS norm is exactly the identity. An attention weight of `1 − 10^−21` rounds to 1 and the leaked `10^−21` rounds away when added to ±1, so the entries are still exactly ±1 after each layer. Nothing drifts with depth: after 255 layers the lead of the top token is 40.0 to the last bit, and a unit test asserts that with `==`.

### The actor: doubling offsets, defined after a full period

The actor has `k` layers with offsets 1, 2, 4, ..., `2^(k−1)`, which add up to `P − 1` with `P = 2^k`. Eight layers give `P = 256`. It computes the same function as a mirror of 255 layers with about one thirtieth of the layers, with one difference: a layer with offset `o` has nothing to look at when `t < o`, and there is no clean fallback. Position `t` is *defined* after layer `i` only if `t ≥ 2^(i+1) − 1`. After all layers the positions from `P − 1` on are defined, and there the stream carries token `t − (P − 1)`.

Undefined positions hold mixtures, and they must not disturb defined ones. A defined position's own target is always defined one layer earlier (`t − 2^i ≥ 2^i − 1`), so the only way to go wrong is an undefined position that draws attention away from the target. Its score depends on the length of its key, and RMS norm sets that length:

- Nothing ever writes to the 46 constants; a layer writes only to the carried entries. So the mean square of any position is at least that of its constants alone, `46·c²/64`.
- A defined position has mean square `(46·c² + 18)/64`.
- After the norm, the constant of an undefined position is therefore at most `sqrt((46·c² + 18)/(46·c²))` times the constant of a defined one, and its key is at most that much longer. A large carried part only makes the key shorter.

With `c = 1` that factor is 1.1795, and `1.1795 × 0.8857 > 1`: an undefined position right next to the target could win. With `c = 4` the factor is 1.0122, so no other position can score above `1.0122 × 0.8857 × 500 = 448.2`, and the target leads by at least 51.8. The values at undefined positions pass through the norm as well, so each entry is at most `√64 = 8` in size and what leaks through a weight of `e^−51.8` is far below float resolution.

The builder uses `c = 4` for the actor and refuses any setting for which this bound leaves a lead under 40 (`disturbance_bound`, `pointer_margin`). With `c = 1` no hostile prompt tried so far makes the actor fail, but there is no proof, so it is not used.

Constants of 4 mean the norm is no longer the identity: it divides by `sqrt(11.78125)`. The head output gain and the output matrix are scaled by the same number to undo it. The carried entries are then ±1 to float accuracy rather than exactly, which is harmless over eight layers.

`selfcheck` runs the actor on eight prompts built to make the early positions as disturbing as possible (a token alternating with its bitwise complement, blocks that cancel, and so on) and checks all 4,104 defined positions.

## Scripting a reply with the actor

The actor emits the read-back of the token 256 places before the one it is about to write. A client therefore decides the reply by where it puts the script in its own message:

```
message = SEP + script + STOP + FILL × f
```

- `SEP` is a stand-in that tokenizes alone, so the first script token cannot fuse with the template text before it.
- `script` is the wanted raw reply, with each special token written as its `B` stand-in.
- `STOP` is the `B` stand-in of the end-of-turn token.
- `FILL` is padding. `f` is chosen so that `script + STOP + FILL × f`, plus whatever the template adds after the message, is exactly 256 tokens.

The first generated token then reads back the first script token, and so on until the model emits end-of-turn. What the template adds after the message is measured, not assumed: one request whose message is filler only makes the actor read the end of the prompt back, and the number of filler characters at the start of that reply gives the count ([`actor.py`](../src/testnzort/actor.py)).

Before any parsed result is judged, the suite checks the raw facts: it renders the same request with the server's `/apply-template`, sends that text to the raw completion endpoint and compares the emitted token ids with the script (`actor.*.said`). A failure there means the prompt did not line up; a failure only in the parsed reply points at the engine's parser or its streaming.

## The model files

`testnzort build` writes GGUF directly with the `gguf` library. For all three instruments the result has the same tensors, bit for bit, and the same header fields as the file llama.cpp's own `convert_hf_to_gguf.py` writes from the same weights saved as a Hugging Face folder (`testnzort build --hf`, then [`tools/compare_with_converter.py`](../tools/compare_with_converter.py)); the only differences are the model name and three `testnzort.*` fields that record the instrument's kind, digest and parameters.

## Numbers

| | dice | mirror | actor |
|---|---|---|---|
| layers | 1 | 255 | 8 |
| stream width | 16 | 64 | 64 |
| parameters | 4,854,864 | 24,015,936 | 19,558,080 |
| file size | 25 MB | 102 MB | 84 MB |
| lead of the right token | by design | 40 logits, exact | 40 logits |
| attention lead of the wanted position | none needed | 57.1 of 500 | at least 51.8 of 500 |

Almost all parameters are the embedding and output matrices, which have one row per token of the 151,669-token Qwen3 vocabulary.
