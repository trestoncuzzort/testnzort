# Draft: the window instrument (sliding-window attention)

*For `docs/instruments.md`, with short pieces for the README at the end. The code is [`src/testnzort/window.py`](../../src/testnzort/window.py); the independent forward pass is [`refolmo.py`](../../src/testnzort/refolmo.py); the checks are in [`window_checks.py`](../../src/testnzort/window_checks.py).*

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

### Three independent computations

`refolmo.py` follows Hugging Face's definition of the architecture and knows nothing of the construction. Transformers' own `Olmo3ForCausalLM` (5.27.1, eager and SDPA attention) gives the derived replies too, for the right window and for the five faults of the table. The GGUF file equals the one llama.cpp's converter makes from the Hugging Face folder: 30 header fields and 36 tensors, bit for bit.

### The checks

All against llama.cpp's server at temperature 0, by token id:

- **window.length**: prompts of 2, 10, 31, 32, 33, 107, 300 and 1,500 tokens.
- **window.reuse**: a second request that repeats the first, goes on from its reply, or leaves it 1, 31, 32, 33, 100 or 300 tokens before the end, and a third that goes on from the second. With default batches (768 cells for the windowed layers), with batches of 64 (256 cells, so they are overwritten during the prompt), and after a reply of 300 tokens written one by one.
- **window.branch**: five prompts that part after the same 300 tokens, with an unrelated prompt in between. llama.cpp b13642 fails it ([draft report](swa-checkpoint-bug.md)).
- **window.shift**: 800 tokens in a context of 512. Without `--swa-full` llama.cpp cannot shift and stops at the end of the context; the reply must be right up to there.
- **window.restore**: a slot saved, overwritten, restored, and asked for the same prompt, a longer one, and one that branches off.
- **window.slots**: requests over two slots at a time, in separate caches and in one shared cache.
- **window.prompt**: a short and a long chat prompt, rendered by the server's `/apply-template` and checked by token id.
- **window.chat**: the same two through the chat endpoint, the only part that runs on other engines. It does not apply to gpt-oss, whose reply format has no place for a prompt read back.

The construction does not depend on the vocabulary: all eight tokenizer families fit in 18 code bits (the largest, gpt-oss, has 200,019 tokens), and the weights of the three layers are the same in all of them.

## Pieces for the README

Table row: | **window** | Three layers that aim just past a sliding window of 32; the distance at which the reply reads the prompt back, 106, says which layers had a window and how wide it was. | Sliding-window attention: size, layers, prompt cache, context shift, saved slots, parallel slots. | 3 layers, 103 MB |

Limits: "One architecture" becomes: plain Llama blocks, and OLMo 3 blocks for sliding windows. Only the standard window is covered, not llama.cpp's chunked and symmetric ones.
