# How the instruments are built

There are seven instruments. No weight in them is trained. This page gives each construction and the arithmetic that makes its output known in advance.

| | Architecture | Builder | Reference |
|---|---|---|---|
| [dice](#dice), [walk](#walk), [mirror and actor](#registers-the-mirror-and-the-actor) | Llama | [`instruments.py`](../src/testnzort/instruments.py) | [`refmodel.py`](../src/testnzort/refmodel.py) |
| [hybrid](#hybrid) | LFM2: short convolutions and attention | [`hybrid.py`](../src/testnzort/hybrid.py) | [`refhybrid.py`](../src/testnzort/refhybrid.py) |
| [moe](#moe) | Mixtral: a gate and eight experts | [`moe.py`](../src/testnzort/moe.py) | [`refmoe.py`](../src/testnzort/refmoe.py) |
| [window](#window) | OLMo 3: sliding-window attention | [`window.py`](../src/testnzort/window.py) | [`refolmo.py`](../src/testnzort/refolmo.py) |

[Adapters and control vectors](#adapters-and-control-vectors) are small files that change three of them in a way that is known as well.

`testnzort selfcheck` builds the models again and compares what the reference, a numpy forward pass of 53 to 86 lines, makes of them with the functions described here. It tests the construction; that the files on disk hold the same tensors is shown separately ([The model files](#the-model-files)).

A block of the Llama architecture is RMS norm, self-attention with rotary positions, RMS norm and a gated MLP, both with residual connections. Before the blocks stands the token embedding, after them a final RMS norm and an output matrix.

The four Llama instruments set every norm gain to 1 and every MLP matrix to 0, so a block changes the stream only through attention. In each the stream has a mean square of exactly 1 where a norm reads it, so the norm changes nothing. `rms_norm_eps` is 1e-30: added to 1 it vanishes in 32-bit and 64-bit floats, and llama.cpp builds of 2024 refuse to start with an epsilon of 0.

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

### The list of alternatives

Beside each generated token an engine can list the most likely ones (`top_logprobs`). Two things about the list are checked.

- **The order.** OpenAI's definition names none, so each engine is held to its own (`Profile.alternatives` in [`suite.py`](../src/testnzort/suite.py), with the source lines for these two): by descending probability for llama.cpp, the drawn token first and then descending for vLLM. The other engines are expected to list by descending probability.
- **The members.** OpenAI defines them as the most likely tokens. `dice.reported.short-list` asks for two, fewer than the dice has faces, so that a token that belongs on the list can be missing from it. llama.cpp b13642 passes, vLLM 0.35.0 [does not](graphics-cards.md#a-drawn-token-can-push-a-likelier-one-off-the-list). The check does not run for gpt-oss, whose reply format has no place for bare digits.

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

## Further checks of llama.cpp's server

The dice and the actor also carry checks of what the server's options, reply fields and request forms promise. The code is in [`serverchecks.py`](../src/testnzort/serverchecks.py), [`apichecks.py`](../src/testnzort/apichecks.py) and [`findings.py`](../src/testnzort/findings.py), the cases are plain data in [`servercases.py`](../src/testnzort/servercases.py). They cover what is listed here and no more.

### Schema

The group `schema` asks what a grammar or a JSON Schema lets through.

- **`schema.stated.*`**: 12 grammars and seven schemas on the dice. At every step of three replies the allowed tokens must keep the ratios of their designed weights, every other token must have probability 0, and the end of the text must be on offer exactly where the text may end. One forbidden token is raised above all others, so the engine's first draw, which it makes without the constraint, never fits. What is allowed comes from [`gbnf.py`](../src/testnzort/gbnf.py), a small reader for llama.cpp's grammar notation written from its [guide](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) and not from its code. For each schema the same language is also written by hand as a grammar, and the reader takes that one.
- **`schema.integer-bounds`**: 106 pairs of a minimum and a maximum. The server returns the grammar it made from each pair; the reader lists the numbers which that grammar allows, and they must be the whole numbers between the two.
- **`schema.tokens-of-several-digits`**: a token such as `25` is on offer only where both digits fit. Five families write each digit as its own token, and there the check does not apply.
- **`schema.const.*`** and **`schema.number`**: a quotation mark and a backslash in a `const` come out as JSON writes them, and `1e-7` can be written where the schema asks for a number.
- **`schema.request-forms`**: one schema, sent in each of the four forms that a chat request has for it.

### Api

The group `api` is about `/v1/messages`, which follows Anthropic's Messages API, `/v1/responses`, which follows OpenAI's Responses API, and answers that the client has begun. The server turns the first two into chat requests, so the turning is checked: does the request reach the model, and does the reply say what the model wrote.

- **Prompts** are counted by the server's own token counters. For a plain `input` and for `instructions`, the number must be that of the family's own template. Where no document says how a text should look in the prompt (several text blocks, an earlier answer as part of the input), it must be at least the number of tokens of the texts.
- **Replies** are scripted. After a prefilled answer the streamed reply is its continuation, on the chat endpoint and on `/v1/messages`; with `echo` the chat reply begins with the prefilled text. In Kimi K2's format the model writes the id of a tool call, and `/v1/messages` must return that id.
- **On the dice**, `/v1/responses` must follow the schema in `text.format`, and `temperature` and `top_p` must change the reply of `/v1/messages`.

### More in four other groups

| Group | Checks | Where the expected values come from |
|---|---|---|
| `dice` | the stated law of 36 more settings: typical-p, top-n-sigma, XTC, DRY, dynamic temperature, `min_keep`, the order of the samplers, the window of the penalties, and the first step of mirostat 1 and 2 | [`samplerlaws.py`](../src/testnzort/samplerlaws.py), over the whole vocabulary: from the papers for typical-p, top-n-sigma and mirostat, from llama.cpp's own description of its options for the others |
| `mirror` | 27 more prompt shapes, as text and in their token count; a prefilled answer; a tool parameter with an enum, and one with the empty schema; HTML in a message | the family's own template and the publisher's tokenizer |
| `mirror` | every vocabulary entry that is text by itself, at the start of a line and after a letter; 7,239 short strings of mixed character classes; the text of every ordinary token | the publisher's tokenizer |
| `actor` | 40 replies cut by stop strings and token limits, whole and streamed, on `/completion` and `/v1/completions` | the bytes of the scripted tokens: the text ends before the first stop string, and a stop string wins over the limit |
| `actor` | the token ids that the chat endpoint generated; one probability record per token with `top_logprobs` 1; the format's markers kept out of the content of a reply with text, and of a streamed reply without any; a number argument in scientific notation | the script |
| `actor` | how many prompt tokens came from the cache, for six prompts in a row | the common beginning of two prompts, less one token for an identical prompt |
| `state` | with `n_keep` 5 and 10 and a prompt of ten tokens, a context shift keeps those tokens and the later half of the rest | the definition of `n_keep`; half of the rest is what the server drops by default |

The functions in `samplerlaws.py` refuse a setting whose threshold lies on a boundary, where rounding would decide. The vocabulary check leaves out text that Unicode composition would change, which has a check of its own, and names in angle brackets. Three families have such an entry that llama.cpp takes for a control token, `</s>`; that is a [finding](findings.md#a-search-for-new-faults-in-llamacpp) with a check of its own. The checks of token ids allow for the [loss of records](findings.md#llamacpp-probability-records-are-lost-for-characters-that-span-several-tokens) inside a character.

### The checks that fail

llama.cpp b13642 passes everything listed above in all eight families, where it applies. The checks in `findings.py` are the ones it fails: 27 checks for the [23 findings of the search](findings.md#a-search-for-new-faults-in-llamacpp), in the groups `dice`, `mirror`, `actor`, `state`, `schema` and `api`, with their expected values from the definitions that the findings name. Beside them stand two controls that make sense only there: `dice.mirostat-2.wide-grammar`, a grammar that refuses nothing, and `actor.stop.whole-character`, the reply of the stop-string finding with a word before the emoji.

## Hybrid

The other instruments are transformers. All an engine remembers for them is the attention cache, one entry per token, which can be cut at any token. Convolution, state-space and recurrent blocks are different: an engine keeps one fixed-size state per sequence, overwrites it at every step, and cannot take it back to an earlier token. It has to save it at the right moments, restore it, copy it between slots and clear it. The hybrid is an instrument for that code.

It is a model file in the LFM2 architecture, the one the LFM2.5 family uses. The checks are in [`hybridsuite.py`](../src/testnzort/hybridsuite.py).

### Why LFM2

Its second kind of block, the short convolution, can be set by hand to an exact shift. With `x` the normed stream, the block computes

```
stream  ←  stream + Out · ( (C·x) ⊙ conv( (B·x) ⊙ (V·x) ) )
conv(u)(t) = k0·u(t−2) + k1·u(t−1) + k2·u(t)
```

(`build_lfm_shortconv` in llama.cpp's `src/models/lfm-base.cpp`.) The two gates `B·x` and `C·x` are linear, with no sigmoid or softmax, so a constant in the stream makes them exactly 1. The kernel is free. The engine's state for the block is `u(t−1)` and `u(t−2)`, for every channel.

This covers convolution state. State-space blocks (Mamba) and recurrent ones (RWKV) keep a state that is updated in another way; there is no instrument for them yet.

### One convolution block

The stream has 64 entries, as in the mirror and the actor: constants of 1, then the carried token as bits written −1 / +1 (16 bits for LFM2.5, 18 for Qwen3). For the carried entries `B` and `C` read a constant, `V` and `Out` copy, and the kernel is `[1, 0, −1]` for a shift by two places or `[0, 1, −1]` for a shift by one:

```
carried(t)  ←  carried(t) + carried(t − o) − carried(t)  =  carried(t − o)        o = 1 or 2
```

So each block needs one of the two columns of its state, and the instrument has blocks of both kinds.

**The start of a sequence.** The state starts as zeros. A position with nothing `o` places back therefore receives `carried(t) + 0 − carried(t) = 0`: its register is empty. This differs from the mirror, whose early positions carry the first token.

### The attention blocks

They are the register layers of the actor, with one change. LFM2 puts an RMS norm on every query and key. A query or key built from six rotary pairs of unit length has length `√6`; the norm over 32 entries scales it to `√32`, whatever the size of the constants. With a gain `w` in both norms, a match scores `w²·32/√32`, and `w² = 500/√32` makes that 500. The wanted position leads by 57.1, as in the actor.

A head whose target lies before the start of the sequence looks at an unspecified mixture of the positions it can see. That is harmless if all of them are empty. Let `D` be the sum of the offsets so far. Positions `t < D` are empty, and a head with offset `o` lacks a target only for `t < o`. So `o ≤ D` is enough, and the builder refuses anything else.

### The whole model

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

### What a wrong state looks like

Suppose the convolutions' state is lost just before position `p`. Block `i` with offset `o` then gives positions `p … p + o − 1` an empty register instead of the right token, and the blocks after it move the error on by the sum `R` of their offsets. The wrong tokens stand at `p + R … p + R + o − 1`: with ten convolutions, at least these 15 places. A few more can be wrong. An empty register makes its position's constants larger, and a convolution that moves a token there multiplies it by them, so its entries are no longer exactly ±1. Whether that changes a token depends on the token and on the number of code bits: with 16 or 18 bits it is mostly the place 249 after the loss. If one block alone loses its state, a token outside that block's own places can be wrong too, so a wrong place points to a block but does not prove which one. `lost_state_shows` computes the 15, and `selfcheck` clears the state in the reference, with the family's own number of code bits, and requires all 15 to be wrong.

A reply shows only the places from the end of the prompt on. For a fault near the end of a prompt that is at least 14 tokens; for a fault more than 255 tokens before the end it is none. This decides how the checks are built. State left over from an earlier prompt shows only after a short prompt, and a reused prefix must end near the end of the new prompt. The reuse checks print how many tokens of the reply were at risk.

### Context shifts

A shift drops tokens from the attention cache and renumbers the later ones. A convolution's state has no positions and stays as it is. No attention block looks further back than 89 places, and a shift in a context of 512 leaves about 255 tokens behind the gap, so every block still finds what it wants, worked out before the shift. The reply goes on as if nothing had been dropped. `selfcheck` runs this in the reference.

### The checks

The group `hybrid`:

| check | what must not change the reply |
|---|---|
| `raw` | prompt lengths of 1 to 2,060, around 256 and around the 512 tokens an engine takes at a time |
| `reuse` | the prompt cache: the same prompt again, a continued one, one that branches off, a shorter one, an unrelated one, and going back |
| `parallel` | two slots answering different prompts at once |
| `shared-prefix`, `n` | slots that take over each other's beginning (`--kv-unified`); three completions of one prompt |
| `slot-restore` | a slot saved to disk and restored into the same slot, into another one, and then left before its end (without the prompt cache in memory) |
| `context-shift` | 900 tokens in a context of 512 |
| `draft` | refused drafts, which have to be taken out of the state again |
| `cache-reuse` | leave to move a cached chunk after a part was cut out (fails at b13642, see [findings](findings.md#llamacpp-cache-reuse-on-a-hybrid-model-goes-on-from-the-wrong-state)) |
| `actor.*` | the family's scripted replies with this model in the actor's place |

### Confirmed outside this code

llama.cpp's converter writes the same 149 tensors and 29 header fields from the LFM2.5 folder. `Lfm2ForCausalLM` of Hugging Face transformers 5.27.1 generates the designed replies, in one pass and step by step with its own cache.

## Moe

In a mixture-of-experts layer a small gate scores the experts for each token, the best `k` are run, and their outputs are added with weights made from the scores. An engine can pick the wrong experts, weight them wrongly, or hand an expert the wrong token's input, and a real model would still answer. In this instrument the gate's scores are set by hand from the last token, and each expert writes a law of its own. So after every token it is known which experts run, with which weights, and what the next-token distribution is. The checks are in [`moechecks.py`](../src/testnzort/moechecks.py).

### The format

The file is a Mixtral model: Llama blocks whose MLP is replaced by a gate and eight experts, two of them used per token.

- llama.cpp loads it as architecture `llama` with two more header fields (`llama.expert_count`, `llama.expert_used_count`) and four tensors per block in place of three (`ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`). Nothing else differs from the four Llama instruments' files. OLMoE and Qwen3-MoE would each need two more norms per block.
- As a Hugging Face folder it is a `MixtralForCausalLM`, which transformers and vLLM have an implementation of. transformers loads it and agrees with the design ([below](#transformers-gives-the-same-answers)); vLLM has not been tried.

The definition is section 2.1 of [Mixtral of Experts](https://arxiv.org/abs/2401.04088): the output is `Σ G(x)_i · E_i(x)` with `G(x) = Softmax(TopK(x·W_g))`. llama.cpp (`build_moe_ffn` in `src/llama-graph.cpp`, called with `norm_w = true`) and transformers take the softmax over all experts, keep the `k` largest and divide by their sum. That is the same function: the sum over all experts cancels.

### The stream

64 entries: 16 for the class of the token, 40 for the experts' laws, 8 unused.

- A token's class is the face it is, or "any other token". Its embedding is `2·H[class]` in the first 16 entries, with `H` the 16 × 16 Hadamard matrix of the walk, and zero elsewhere. The mean square is `16 · 4 / 64 = 1`, so RMS norm changes nothing.
- Attention adds zero, as in the dice.
- `x·H[c]ᵀ / 32` is 1 if the token has class `c` and 0 otherwise, because `H·Hᵀ = 16·I`. The gate and the experts both read the token this way.

**The gate** is `S·H / 32`, where `S[expert, class]` is the designed score. The scores are multiples of 2⁻¹⁰, no larger than 21.5, so the products are multiples of 2⁻¹⁴, every partial sum fits in a 32-bit float, and the gate's scores equal the design bit for bit.

**An expert** is `w2 · (silu(w1·x) * (w3·x))` with 16 hidden units.

- `w1` gives 32 for every unit, whatever the token (column 0 of `H` is all ones). `silu(32) = 32 / (1 + e⁻³²)`, and `e⁻³² = 1.3e-14` vanishes when added to 1 in 32-bit floats. So the nonlinearity returns exactly 32.
- `w3` gives 1 in the unit of the token's class and 0 in the others.
- `w2` of expert `e` sends the unit of class `c` to one of the 40 law places, with a weight that makes the result 2⁻¹⁰.

So after the block the entry of the law "expert `e` after class `c`" holds `weight_e · 2⁻¹⁰`, and all other law entries are zero.

**The laws.** The ten designed logits of the dice, rounded to multiples of 2⁻¹⁰ as in the walk, are permuted. After face `c`, expert `e` gives face `i` the logit number `(m·i − 3c − 5⌊e/4⌋) mod 10`, with `m = 1, 3, 7, 9` for `e mod 4 = 0, 1, 2, 3`. After any other token (`c = 10`) it takes the next `m` in that row, and 1 after 9. So the eleven laws of an expert are all different, and after any one token the eight experts write eight different laws. An expert run on another position's input therefore shows as well: for each of the 110 pairs of different tokens some face's log-probability changes by more than 1.

**The output matrix** holds the 40 laws as columns, multiplied by 2¹⁰. The last norm is still the identity: the law entries add at most `2⁻²⁰` to a sum of squares of 64, which is less than half a unit in the last place. The logits are therefore

```
logit[token] = Σ_e weight_e · law_e[token]
```

The mixture is one of logits, not of probabilities. Every other token has the logit −40 in all laws, and so in every mixture whose weights sum to 1. If the weights do not sum to 1, all logits shrink together, which is a temperature above 1 and shows in the faces' probabilities.

**The second block** adds zero. It is there because llama.cpp runs the last block only for the positions whose output is wanted (`inp_out_ids` in `src/models/llama.cpp`). With the working layer in the first block, every token of a prompt goes through the router, in one batch, with different experts for different rows.

### The routing table

With the file's own `k = 2`. `δ = 2⁻¹⁰`. Experts that are not named score lower: at most −1, and at most −20 in the first two rows.

| Last token | Scores | Experts and weights | What it is for |
|---|---|---|---|
| `0` | E0: 20 | E0 | one expert's law |
| `1` | E5: 20 | E5 | one expert's law |
| `2` | E1: ln 3, E6: 0 | 0.75 E1 + 0.25 E6 | weights |
| `3` | E7: ln 1.5, E2: 0 | 0.60 E7 + 0.40 E2 | the higher-numbered expert has more weight |
| `4` | E3: ln 9, E4: 0 | 0.90 E3 + 0.10 E4 | weights |
| `5` | E2: 1, E4: 1 | 0.5 E2 + 0.5 E4 | a tie that has one answer: both are chosen |
| `6` | E3: 2, E1: 1, E6: 1 − δ | 0.731 E3 + 0.269 E1 | near tie for the second place |
| `7` | E3: 2, E6: 1, E1: 1 − δ | 0.731 E3 + 0.269 E6 | the same near tie the other way round |
| `8` | E7: 2, E0: 1, E5: 1 | 0.731 E7 + 0.269 (E0 or E5) | a tie that the definition leaves open |
| `9` | E6: 0.2002, E0: 0 | 0.55 E6 + 0.45 E0 | weights |
| any other | E4: 0.8477, E5: 0 | 0.70 E4 + 0.30 E5 | weights |

The logarithms are rounded to multiples of 2⁻¹⁰, so the weights are those numbers to about 1e-4; the checks use the exact values. In rows 2 to 9 and the last one, the experts that are not chosen hold a real share of the softmax over all eight, so weights left without the division by the chosen ones' sum give another law. In these rows each of four faults moves some face's probability by more than 0.01: that missing division, one expert instead of two, the third expert in place of the second, and the two weights exchanged (in row 5 the weights are equal, so there is nothing to exchange).

**The open tie.** The paper does not say which of two equal scores is in the top `k`. llama.cpp sorts with `std::sort` and compares scores only (`cmp_argsort` in `ggml/src/ggml-cpu/ops.cpp`), and C++ does not define the order of equal elements there. So either answer passes after the token `8`, any third one fails, and the one the engine gave is reported for information. The two engines tried so far differ: llama.cpp b13642 on a CPU takes E0, transformers 5.27.1 (`torch.topk`, CPU) takes E5. Neither is wrong.

### What is exact

**Bit for bit**, by the arithmetic above: the gate's scores; each expert's output; and the logits where one expert has the whole weight or two have equal weights. That is the rows `0`, `1` and `5`, and every row when `k = 1`. With one expert the runner-up is 40 or more below, `e⁻⁴⁰ = 4e-18`, so the weight is exactly 1 and the runner-up's term rounds away. With two equal scores both weights are `p / 2p = 0.5`.

**Within a tolerance**, elsewhere: the weights come from an exponential, which every implementation rounds in its own way. With `u = 2⁻²⁴`:

- ggml states an error below 2 units in the last place for its vector exponential, at most `4u`. Dividing by the sum over all experts adds one rounding (an error in that sum itself is common to all experts and cancels), so each term is off by `5u`. Adding up the `k` chosen ones adds `(k − 1)u` to the `5u` of its terms, and the last division one more. A weight is therefore off by at most `(10 + k)u` of itself.
- Multiplying by the law and adding `k` terms adds at most `k` roundings.
- So a logit whose terms are at most `B` in size is off by at most `(10 + 2k)·u·B`. For a face `B = 4.61`, which gives 3.8e-6 with `k = 2`. For any other token `B = 40`, which gives 3.3e-5.
- An error `d` in the logits moves a log-probability by at most `2d`. The checks allow that much on top of the 1e-5 that they allow the engine's own log-softmax everywhere: 1.8e-5 for a face with `k = 2`.

This bounds arithmetic in 32-bit floats. An engine that runs the router or the experts in half precision needs its own, wider bound.

**On a graphics card** llama.cpp multiplies the gate matrix with about 11 significant bits when it works on several tokens at once, and the matrix has entries that need up to 15. The tolerance is not widened for that. `short_scores` works out the scores that this rounding gives, and with layers on a card a record may follow the law from those scores in place of the exact one, to the same tolerance. [graphics-cards.md](graphics-cards.md#fewer-bits-for-several-tokens-at-once) has the measurements.

### The checks

Two groups, for llama.cpp's server:

- **`moe`**: the probabilities stated after each of the eleven cases, behind a prompt of 24 and one of 700 mixed tokens; eleven sampled replies of 48 tokens with the right law at every position; the same streamed, with the prompt in the cache, and with two requests side by side (told from the times at which their tokens arrive); and the same file with 1, 3 and 8 experts per token, set with llama.cpp's `--override-kv llama.expert_used_count=int:K`. With layers on a card, `moe.gate-precision` reports for information how many records followed the law of the rounded gate.
- **`moedraw`**: 10,000 or more drawn tokens for each of the eleven cases.

As a control, the group `moe` was run with the engine forced to one expert per token: 15 of its 18 checks fail. The three that pass are the two cases with a single expert and the check that asks for one expert.

`testnzort selfcheck` compares the numpy reference with the design after every case, for `k` = 1, 2, 3 and 8. The reference works token by token, so it has no grouping of rows by expert to get wrong.

### Transformers gives the same answers

[`tools/transformers_moe.py`](../tools/transformers_moe.py) loads the folder that `build --hf` writes in Hugging Face transformers' `MixtralForCausalLM` and compares the logits with the design after every routing case, for 1, 2, 3 and 8 experts per token: 44 cases, in each of the eight families. transformers 5.27.1 with PyTorch 2.16.0, in 32-bit floats on a CPU, gives the designed logits bit for bit in every case that the section on exactness says is exact, and is within 4e-7 on the faces' log-probabilities in the others.

The two implementations share little in this layer. transformers scores with `torch.topk` and loops over the experts, picking out each one's tokens; ggml sorts the scores and multiplies by all experts in one operation that groups the rows itself.

```sh
testnzort build --only moe --hf --out out-moe
python tools/transformers_moe.py out-moe/moe-qwen3-hf out-moe/manifest.json      # needs torch and transformers
```

### What it does not show

- One router design: softmax over the experts, weights normalised over the chosen ones, SiLU-gated experts. Sigmoid gates, expert groups, a selection bias, shared experts and unnormalised weights (OLMoE, DeepSeek, Llama 4 and others) are other code paths.
- Hand-set weights in 32-bit floats. Quantized experts and expert caches on a GPU are not touched.
- The scores depend on the last token only, and attention does nothing here.

## Window

In some models a layer may only look back a fixed number of positions. With a window of `w`, position `t` sees position `s` when `t − s < w`: itself and the `w − 1` positions before it. llama.cpp (`is_masked_swa` in `src/llama-hparams.h`: masked when `p1 - p0 >= n_swa`) and Hugging Face transformers (`sliding_window_overlay`: visible when `kv_idx > q_idx - sliding_window`) say the same. An engine can get the size wrong by one, give the window to the wrong layers, or lose track of it when it reuses, shifts, saves or shares its cache.

The window instrument is a register of three layers, like the mirror, but each head aims a little further back than a window of 32 lets it see:

| layer | kind | aims | reads |
|---|---|---|---|
| 0 | windowed | 38 back | 31 back, the last position it sees |
| 1 | full | 44 back | 44 back |
| 2 | windowed | 41 back | 31 back |

Position `t` ends up carrying token `max(t − 106, 0)`, because 31 + 44 + 31 = 106. After a prompt the model therefore reads the prompt back from 106 places back, like a mirror with a period of 107. Any other choice of windows gives another distance.

### Why OLMo 3

The instrument has to be a windowed architecture that engines really load. About 45 of llama.cpp's model files set a window. OLMo 3 (`Olmo3ForCausalLM`, llama.cpp's `olmo2.cpp`) was chosen because:

- its windowed and its full layers both use rotary positions, and a register head finds its place by them. In EXAONE 4, Cohere 2, Maple and Maion-Coder the full layers have none (`rope_pattern = is_swa_impl`), so a head there cannot be aimed;
- it has a plain gated MLP, a separate output matrix and no scale on the embedding or the logits. Others add experts (Mellum, Maple), gates on the attention output (Spark 2.5, Muse Glimmer), attention sinks (Granite) or an embedding scale (Gemma);
- the kind of every layer is in the file (`layer_types`, `sliding_window_pattern`), so a pattern can be chosen that no default gives.

### A head that reads the oldest position it can see

The mirror's heads only need the wanted position to beat all others. Here the wanted position is often hidden, so what a head does then has to be designed too. Its score depends on the distance `n` between a position and the aim:

```
score = S · f(n),    f(n) = Σ_j c_j · cos(n·θ_j),    θ_j = 500000^(−j/40),    S = 2500

pair j        0      1      2      3      5      9
share c_j   0.011  0.022  0.015  0.047  0.038  0.867
```

The slow pair 9 makes the score rise over the whole way to the aim, and the fast pairs keep the last steps, where a cosine is flat, steep enough. The shares were found by linear programming and rounded to thousandths. Nothing rests on how they were found: `pointer_margin` computes the two facts that matter, and the builder refuses to go on without them.

1. For `n = 0 … 43`, `S·(f(n) − f(n + 1)) ≥ 44.0`. Every step towards the aim raises the score by at least 44.
2. For every `n` from 45 to 8,192, `S·(f(0) − f(n)) ≥ 44.0`. No position beyond the aim comes near it.

So a head with aim `a` reads the position `min(a, w − 1, t)` places back: the aim if it is visible, else the last position the window shows, else the first token. After the softmax any other position has a weight of at most `e^−44 = 8e-20`. Because the winner is always one single position, no mixture forms, and unlike in the actor the aims need no condition on each other near the start of the prompt: three moves of `max(t − r_i, 0)` make `max(t − Σ r_i, 0)`.

### The norms

An OLMo 3 block has no norm in front of its attention and MLP. It has one behind each, before the result is added to the stream, and one on all queries and one on all keys of a position:

```
h = h + norm(attention(h))        with queries norm(Q·h) and keys norm(K·h)
h = h + norm(mlp(h))
```

The mirror's trick, adding the new token and subtracting the old one, does not survive this: the size of that difference depends on the two tokens, and the norm would divide by it. So nothing is subtracted. The stream has 80 entries and a slot for each stage:

```
[ 1 1 1 1 1 1 | 0 0 | own token | read by layer 0 | read by layer 1 | read by layer 2 ]
  6 constants  balance   18 bits       18 bits           18 bits           18 bits
```

Layer `i` reads slot `i` at the position it looks at and writes slot `i + 1`, which was 0. Each norm is then exact:

- **Queries and keys.** `Q` and `K` copy the first constant to all 80 entries, so the norm sees all ones and changes nothing. Its gains then set the vectors: with `A_j² = S·√80·c_j`, the query's pair `j` is `(A_j, 0)` and the key's is `(A_j·cos(θ_j·a), A_j·sin(θ_j·a))`. No token is read, so where a head looks never depends on the text.
- **Behind the attention.** The output has 18 code bits and two constants, 20 entries of ±1 among 80. Its mean square is 1/4 and its root exactly 1/2. The norm multiplies by 2 and its gain is 0.5. The two constants go to the two balance entries, added in layer 0, subtracted in layer 1, added in layer 2.
- **Behind the MLP.** The MLP is zero, and `0 / √(0 + 1e-30) = 0`.
- **At the end.** All 80 entries are +1 or −1, so the mean square is exactly 1.

The output matrix is the registers' own: 20 times the code of the token to name, with the same stand-ins for special tokens. The top token leads by exactly 40 logits at every position. There is no rounding on the way: the leaked weight of `8e-20` vanishes when it is added to ±1, and the other factors (2, 0.5 and 20) are exact. `selfcheck` requires 40.0 to the last bit. llama.cpp keeps its keys in 16-bit floats, which moves a score by less than 2, far less than 44.

### What each fault looks like

The aims lie 7, 13 and 10 places beyond the edge of the window. A layer that wrongly has no window reads that much further, one that wrongly has one that much less, and a window of another size moves every windowed layer by the difference.

| fault | layers read | reply comes from |
|---|---|---|
| none | 31 + 44 + 31 | 106 places back |
| window one too small | 30 + 44 + 30 | 104 |
| window one too large | 32 + 44 + 32 | 108 |
| no window | 38 + 44 + 41 | 123 |
| a window on every layer (also: the usual "every fourth layer is full" instead of the file's pattern) | 31 + 31 + 31 | 93 |
| windows on the wrong layers | 38 + 31 + 41 | 110 |

No three numbers with a largest one below 13 do what 7, 10 and 13 do: all 22 combinations (each layer windowed or not, the window 31, 32 or 33) have different sums. `signatures` lists them and refuses aims for which two agree. A prompt that holds no token twice makes this readable from a single generated token, so a fault that only begins somewhere in a reply is seen at that token. `selfcheck` runs all 22 through the reference with the window changed and requires 22 different replies, each the derived one.

What it cannot tell: a window of 42 or more looks like no window, since the heads of the two windowed layers aim 38 and 41 places back. After a prompt of one token the reply is that token for ever, whatever the window.

### Confirmed outside this code

`refolmo.py` follows Hugging Face's definition of the architecture and knows nothing of the construction. Transformers' own `Olmo3ForCausalLM` (5.27.1, eager and SDPA attention) gives the derived replies too, for the right window and for the five faults of the table. The GGUF file equals the one llama.cpp's converter makes from the Hugging Face folder: 30 header fields and 36 tensors, bit for bit.

### The checks

They are in [`window_checks.py`](../src/testnzort/window_checks.py). All run against llama.cpp's server at temperature 0, by token id:

- **window.length**: prompts of 2, 10, 31, 32, 33, 107, 300 and 1,500 tokens.
- **window.reuse**: a second request that repeats the first, goes on from its reply, or leaves it 1, 31, 32, 33, 100 or 300 tokens before the end, and a third that goes on from the second. Every reply is at least one period long, 107 tokens, so it names each of the prompt's last 107 tokens. With default batches (768 cells for the windowed layers), with batches of 64 (256 cells, so they are overwritten during the prompt), and after a reply of 300 tokens written one by one.
- **window.branch**: five prompts that part after the same 300 tokens, with an unrelated prompt in between. llama.cpp b13642 fails it ([findings](findings.md#llamacpp-a-restored-sliding-window-checkpoint-can-be-one-position-short)).
- **window.shift**: 800 tokens in a context of 512. Without `--swa-full` llama.cpp cannot shift and stops at the end of the context; the reply must be right up to there, and reach there.
- **window.restore**: a slot saved, overwritten, restored, and asked for the same prompt, a longer one, and one that branches off. The server runs without its prompt cache in memory, which would hand the same tokens back if the restore did nothing. After a branch llama.cpp often takes nothing from the restored slot; the check is then information, not a pass (3 of 6 cases).
- **window.swa-full**: a prompt of 140 tokens and a first reply, another prompt, and then a request that goes back into the first one, with llama.cpp's option `--swa-full`: the same prompt again, or one that leaves it after 120 tokens, through the prompt cache in memory and through a slot file. llama.cpp b13642 fails three of these nine checks ([findings](findings.md#llamacpp-with---swa-full-a-restored-state-lacks-cells)). The other six are controls: a first reply of one token (from memory and from a file), one as long as the window, nothing in between, a chat that goes on, and `cache_prompt` off. **window.swa-default** is the same sequence without the option, two checks. When a reply is wrong, the check says whether it is exactly the reply from a state that holds only its last 32 windowed cells. That reply is worked out from the construction (`expect_short`), and `selfcheck` confirms it with those cells hidden in the reference.
- **window.slots**: requests over two slots at a time, in separate caches and in one shared cache.
- **window.prompt**: a short and a long chat prompt, rendered by the server's `/apply-template` and checked by token id.
- **window.chat**: the same two through the chat endpoint, the only part that runs on other engines (so far Ollama and llama-cpp-python). It does not apply to gpt-oss, whose reply format has no place for a prompt read back.

The construction does not depend on the vocabulary: all eight tokenizer families fit in 18 code bits (the largest, gpt-oss, has 200,019 tokens), and the weights of the three layers are the same in all of them.

## Adapters and control vectors

The code is [`adapters.py`](../src/testnzort/adapters.py); the checks are the group `adapter` in [`adapter_checks.py`](../src/testnzort/adapter_checks.py).

### Low-rank adapters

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

### Control vectors

A control vector is added to the stream after a layer. Added to the actor after its last layer, only the final norm and the output matrix follow. The vector is +4 on the entries that carry chosen bits of the token and 0 elsewhere. An entry of ±1 becomes +3 or +5: the bit reads as set, whatever it was. At a negative scale it reads as cleared. The norm divides all entries by the same number, which changes no order. So the actor reads back token `x | mask`, or `x & ~mask`. The tokens are the same for every scale above 1/4 in size. The lead over the runner-up is not: with `h` the entries of the code and `m` the root mean square of the stream it is `40·min|h|/m`, between 30.2 and 40 logits at the scales used. The checks compare tokens and lead; a scale 1% off shows.

### What the group checks in llama.cpp

Stated probabilities (16 records, difference of a log-probability at most 1e-5; on the walk up to 1.4e-5 more for tokens that are no face, because a graphics card may give the inverse square root of the final norm 2 units in the last place off) and 10,000 drawn tokens, for: `--lora`, `--lora-scaled`, two adapters, `--lora-init-without-apply`, `POST /lora-adapters`, the `lora` field of a request, two requests side by side at one scale, two with different scales sent at the same time, and back at scale 0. Stated probabilities or exact tokens only: the `lora` field of a chat request, lists that leave an adapter out, empty lists, the prompt cache, the walk and actor adapters, control vectors with a scale, and two of them with a layer range that takes in only one. llama.cpp does not compute two requests with different scales side by side: the second waits until the first has ended. The checks see this from the times at which the tokens arrive and record it as information, not as a pass. The pair at one scale does run side by side.

### Not covered

Adapters for models with quantized weights, adapters with an `alpha` of 0 (llama.cpp then leaves out `alpha / r`; the paper does not define it), adapters with invocation tokens (aLoRA), normalization vectors in adapter files (llama.cpp ignores them), and engines other than llama.cpp.

## The model files

`testnzort build` writes GGUF directly with the `gguf` library. [`tools/compare_with_converter.py`](../tools/compare_with_converter.py) compares the result with the file that llama.cpp's own `convert_hf_to_gguf.py` writes from the same weights saved as a Hugging Face folder (`testnzort build --hf`). For the four Llama instruments, moe and window this was done in all eight families, for the hybrid in the LFM2.5 family. The two files have the same tensors, bit for bit, and the same header fields. The comparison leaves out the model name, the size label and the `testnzort.*` fields that record the instrument's kind, digest and parameters. For Nex-N2-mini the converter also writes `general.basename` and `general.finetune`, which it reads from the model's name.

The build is deterministic. The sha256 of the seven Qwen3 files are pinned in the tests. GitHub's runners with Linux x64, Linux arm64, macOS and Windows build all seven with those same digests ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52116455670)).

## Numbers

For the Qwen3 family:

| | dice | walk | mirror | actor | hybrid | moe | window |
|---|---|---|---|---|---|---|---|
| layers | 1 | 1 | 255 | 8 | 16 | 2 | 3 |
| stream width | 16 | 16 | 64 | 64 | 64 | 64 | 80 |
| parameters | 4,854,864 | 4,854,864 | 24,015,936 | 19,558,080 | 19,704,768 | 19,496,896 | 24,350,640 |
| file size | 25 MB | 25 MB | 102 MB | 84 MB | 85 MB | 84 MB | 103 MB |
| logits | the design, bit for bit | the design, bit for bit | lead of 40, exact | lead of 40 | lead of at least 40 | bit for bit where one expert or two equal ones run, else within 3.8e-6 on a face | lead of 40, exact |
| attention lead of the wanted position | none needed | none needed | 57.1 of 500 | 57.1 of 500 | 57.1 of 500 | none needed | 44.0 of 2,500 |

Most parameters are the embedding and output matrices, which have one row per token of the 151,669-token Qwen3 vocabulary. In the mirror 19% are in the blocks.
