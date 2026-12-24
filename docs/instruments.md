# How the instruments are built

Each instrument is a model file in the plain Llama architecture: token embedding, a stack of blocks (RMS norm, self-attention with rotary positions, RMS norm, gated MLP, both with residual connections), a final RMS norm and an output matrix. No weight is trained. This page gives each construction and the arithmetic that makes its output known in advance. The code is [`src/testnzort/instruments.py`](../src/testnzort/instruments.py). `testnzort selfcheck` builds the models again and compares what the numpy forward pass in [`refmodel.py`](../src/testnzort/refmodel.py) makes of them with the functions described here. It tests the construction; that the files on disk hold the same tensors is shown separately ([The model files](#the-model-files)).

All four set every norm gain to 1 and every MLP matrix to 0, so a block changes the stream only through attention. In all four the stream has a mean square of exactly 1 where a norm reads it, so the norm changes nothing. `rms_norm_eps` is 1e-30: added to 1 it vanishes in 32-bit and 64-bit floats, and llama.cpp builds of 2024 refuse to start with an epsilon of 0.

## Dice

The dice has one block with one attention head and a stream of width 16. (PyTorch's attention kernels take no head narrower than 16.)

- Every embedding row is all ones.
- Every matrix of the block is zero.
- Column 0 of the output matrix holds the designed logit of each token: `log p` for the ten faces and −40 for every other token. The other columns are zero.

RMS norm of an all-ones vector divides it by `sqrt(mean(1)) = 1`, which changes nothing. The block adds zero. So the vector that reaches the output matrix is all ones at every position, whatever tokens the context holds, and

```
logit[i] = W[i, 0] * 1 + 0 + ... + 0 = W[i, 0]
```

Only one term of the sum is not zero, and adding zero is exact in floating point in any order. The logits therefore equal the stored 32-bit values bit for bit. The probabilities are the softmax of those values; the suite computes its expectations from the stored values, not from the nominal 0.30, 0.20, ..., so a float32 rounding of `log p` is not counted as an engine error.

The −40 floor matters at high temperature. At temperature 1 the 151,659 floor tokens hold 6e-13 of the probability together. At temperature 2 each one's logit is halved and together they hold 1.1e-4, about one draw in ten thousand. The laws in [`laws.py`](../src/testnzort/laws.py) carry the floor tokens along, so that draw is expected rather than counted against the engine.

## Walk

The walk is a dice with a memory of one token. After face `c` the law is the dice's own, moved round by `3·c` places; after any other token it is the dice's own. It is for faults that a constant law cannot show: a token sampled from the logits of the wrong position, a draft model whose guesses leak into the result, replies that mix when several are generated at once.

- A token's embedding is a row of a 16 × 16 Hadamard matrix `H`, whose entries are all +1 or −1. Which row depends on the token's class: the face it is, or "not a face". The mean square is 1, so the norm changes nothing, and the block adds zero.
- The output matrix is `L·H / 16`, where `L[token, class]` is the designed logit.

`H·Hᵀ = 16·I`, so the logits are `L[:, class]`. The designed logits are rounded to multiples of 2⁻¹⁰. Every term of the sum is then a multiple of 2⁻¹⁴ and no larger than 40, which a 32-bit float holds exactly, and so is every partial sum. The logits therefore equal the design bit for bit, in any order of summation.

## Registers: the mirror and the actor

Both are shift registers. The stream has 64 entries:

```
[ 1, 1, ..., 1 | b1, b2, ..., b18 ]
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

The last norm passes the carried bits to the output matrix. The row of token `y` holds `β` times the code of the token that reads back as `y`, with `β = 20`. If the stream carries token `x`, the row that matches gets `18·β = 360` and every other row differs in at least one bit and gets at most `16·β = 320`. The model's top token therefore leads by exactly 40 logits, and at temperature 1 the chance that a sampler draws any other token is below `10^−12`. The reply is the script under any ordinary temperature, top-k, top-p or min-p.

A repetition penalty is different. It divides the positive logit of a token that the prompt already holds, and the scripted token is always in the prompt: the lead becomes `360/r − 320`, which is 7.3 at `r = 1.1` and negative above `r = 1.125`. Requests to a register must leave the penalties off.

### Stand-ins for special tokens

A model that reads back `<|im_end|>` would end its own turn, and one that reads back `<tool_call>` would wake the engine's parser. So the output rows are permuted in cycles of three:

```
special token s  →  stand-in A(s)  →  stand-in B(s)  →  s
```

A special token in the context is read back as the character `A(s)`, which is harmless. Writing the character `B(s)` in a prompt makes the model emit the real special token. Every other token reads back as itself. This holds for the first `2P` generated tokens. After that the model reads back its own stand-ins and starts to emit real special tokens, end-of-turn among them, so the checks that generate for longer use prompts without special tokens. The builder refuses a map that is not a permutation. The stand-ins are rare single-character tokens, chosen per tokenizer and checked: the `B` set, the filler and the separator must tokenize alone next to typical neighbours and next to themselves ([`tok.py`](../src/testnzort/tok.py)).

### The mirror: unit offsets, exact everywhere

The mirror has `P − 1` layers, each with offset 1.

At position 0 the head with offset 1 has nothing before it to look at. Attention is causal, so position 0 is the only position it can see, and it reads its own carried token back: nothing changes. At every other position the wanted position exists. By induction, after `L` layers the stream at position `t` carries token `max(t − L, 0)`. So when the mirror generates after a prompt of `n ≤ P` tokens, it emits the first token `P + 1 − n` times and then the rest of the prompt in order. The length of that first run gives `n`, and the whole prompt can be read back (`mirror_decode`), with one gap: a prompt that begins with several equal tokens reads back like one that begins with a single one, so the number of prompt tokens the engine reports is checked as well.

Every entry of the stream is +1 or −1. Its mean square is exactly 1, so RMS norm is exactly the identity. An attention weight of `1 − 10^−21` rounds to 1 and the leaked `10^−21` rounds away when added to ±1, so the entries are still exactly ±1 after each layer. Nothing drifts with depth: `selfcheck` requires the lead of the top token to be 40.0 to the last bit after 255 layers.

### The actor: doubling offsets, the same function

The actor has `k` layers with offsets 1, 2, 4, ..., `2^(k−1)`, which add up to `P − 1` with `P = 2^k`. Eight layers give `P = 256`. It computes the same function as a mirror of 255 layers, at every position, with about one thirtieth of the layers.

**Why, also near the start of the prompt.** Let `D` be the sum of the offsets of the layers so far. Claim: position `t` carries token `max(t − D, 0)`. Before the first layer `D = 0` and this is true. The next offset is `o = D + 1`.

- For `t ≥ o` the wanted position `t − o` exists. All keys have the same length, so it wins by the margin computed above, and `t` receives token `max(t − o − D, 0)`.
- For `t < o` the wanted position does not exist. The head can only see positions `0` to `t`, and `t ≤ D`, so all of them carry token 0. An average of equal codes is that code, whatever the weights are.

So the claim holds after the layer, and no mixture of different tokens ever forms, for any prompt. The argument needs each offset to be at most 1 plus the sum of the earlier ones; the builder refuses anything else.

At early positions the average of equal codes is ±1 to float accuracy, not exactly, so the actor's lead is 40 to about one part in a million there. `selfcheck` runs it on eight prompts built to be as disturbing as possible (a token alternating with its bitwise complement, blocks that cancel, and so on) and checks all 6,144 positions.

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

`testnzort build` writes GGUF directly with the `gguf` library. [`tools/compare_with_converter.py`](../tools/compare_with_converter.py) compares the result with the file that llama.cpp's own `convert_hf_to_gguf.py` writes from the same weights saved as a Hugging Face folder (`testnzort build --hf`). For all eight families and all four instruments the two have the same tensors, bit for bit, and the same header fields. The comparison leaves out the model name, the size label and the `testnzort.*` fields that record the instrument's kind, digest and parameters. For Nex-N2-mini the converter also writes `general.basename` and `general.finetune`, which it reads from the model's name.

The build is deterministic. The sha256 of the four Qwen3 files are pinned in the tests, and three different machines have produced the same bytes.

## Numbers

| | dice | walk | mirror | actor |
|---|---|---|---|---|
| layers | 1 | 1 | 255 | 8 |
| stream width | 16 | 16 | 64 | 64 |
| parameters | 4,854,864 | 4,854,864 | 24,015,936 | 19,558,080 |
| file size | 25 MB | 25 MB | 102 MB | 84 MB |
| logits | equal to the design bit for bit | equal to the design bit for bit | lead of 40, exact | lead of 40 |
| attention lead of the wanted position | none needed | none needed | 57.1 of 500 | 57.1 of 500 |

Most parameters are the embedding and output matrices, which have one row per token of the 151,669-token Qwen3 vocabulary. In the mirror 19% are in the blocks.
