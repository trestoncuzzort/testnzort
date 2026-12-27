# The mixture-of-experts instrument

*Draft for `docs/instruments.md`. The code is `src/testnzort/moe.py` (the builder and the expected values), `refmoe.py` (the numpy reference) and `moechecks.py` (the checks).*

In a mixture-of-experts layer a small gate scores the experts for each token, the best `k` are run, and their outputs are added with weights made from the scores. An engine can pick the wrong experts, weight them wrongly, or hand an expert the wrong token's input, and a real model would still answer. In this instrument the gate's scores are set by hand from the last token, and each expert writes a law of its own. So after every token it is known which experts run, with which weights, and what the next-token distribution is.

## The format

The file is a Mixtral model: Llama blocks whose MLP is replaced by a gate and eight experts, two of them used per token.

- llama.cpp loads it as architecture `llama` with two more header fields (`llama.expert_count`, `llama.expert_used_count`) and four tensors per block in place of three (`ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`). Nothing else differs from the other instruments' files. OLMoE and Qwen3-MoE would each need two more norms per block.
- As a Hugging Face folder it is a `MixtralForCausalLM`, which transformers and vLLM have an implementation of. transformers loads it and agrees with the design ([below](#a-second-implementation)); vLLM has not been tried.

The definition is section 2.1 of [Mixtral of Experts](https://arxiv.org/abs/2401.04088): the output is `Σ G(x)_i · E_i(x)` with `G(x) = Softmax(TopK(x·W_g))`. llama.cpp (`build_moe_ffn` in `src/llama-graph.cpp`, called with `norm_w = true`) and transformers take the softmax over all experts, keep the `k` largest and divide by their sum. That is the same function: the sum over all experts cancels.

## The stream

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

**The laws.** The ten designed logits of the dice, rounded to multiples of 2⁻¹⁰ as in the walk, are permuted. After class `c`, expert `e` gives face `i` the logit number `(m·i − 3c − 5⌊e/4⌋) mod 10`, with `m = 1, 3, 7, 9` for `e mod 4 = 0, 1, 2, 3`. After any one token the eight experts write eight different laws. An expert's law depends on the token, so an expert run on another position's input shows as well.

**The output matrix** holds the 40 laws as columns, multiplied by 2¹⁰. The last norm is still the identity: the law entries add at most `2⁻²⁰` to a sum of squares of 64, which is less than half a unit in the last place. The logits are therefore

```
logit[token] = Σ_e weight_e · law_e[token]
```

The mixture is one of logits, not of probabilities. Every other token has the logit −40 in all laws, and so in every mixture whose weights sum to 1. If the weights do not sum to 1, all logits shrink together, which is a temperature above 1 and shows in the faces' probabilities.

**The second block** adds zero. It is there because llama.cpp runs the last block only for the positions whose output is wanted (`inp_out_ids` in `src/models/llama.cpp`). With the working layer in the first block, every token of a prompt goes through the router, in one batch, with different experts for different rows.

## The routing table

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

## What is exact

**Bit for bit**, by the arithmetic above: the gate's scores; each expert's output; and the logits where one expert has the whole weight or two have equal weights. That is the rows `0`, `1` and `5`, and every row when `k = 1`. With one expert the runner-up is 40 or more below, `e⁻⁴⁰ = 4e-18`, so the weight is exactly 1 and the runner-up's term rounds away. With two equal scores both weights are `p / 2p = 0.5`.

**Within a tolerance**, elsewhere: the weights come from an exponential, which every implementation rounds in its own way. With `u = 2⁻²⁴`:

- ggml states an error below 2 units in the last place for its vector exponential, at most `4u`. Dividing by the sum over all experts adds one rounding (an error in that sum itself is common to all experts and cancels), so each term is off by `5u`. Adding up the `k` chosen ones adds `(k − 1)u` to the `5u` of its terms, and the last division one more. A weight is therefore off by at most `(10 + k)u` of itself.
- Multiplying by the law and adding `k` terms adds at most `k` roundings.
- So a logit whose terms are at most `B` in size is off by at most `(10 + 2k)·u·B`. For a face `B = 4.61`, which gives 3.8e-6 with `k = 2`. For any other token `B = 40`, which gives 3.3e-5.
- An error `d` in the logits moves a log-probability by at most `2d`. The checks allow that much on top of the 1e-5 that they allow the engine's own log-softmax everywhere: 1.8e-5 for a face with `k = 2`.

This bounds arithmetic in 32-bit floats. An engine that runs the router or the experts in half precision needs its own, wider bound.

## The checks

Two groups, for llama.cpp's server:

- **`moe`**: the probabilities stated after each of the eleven cases, behind a prompt of 24 and one of 700 mixed tokens; eleven sampled replies of 48 tokens with the right law at every position; the same streamed, with the prompt in the cache, and with two requests side by side; and the same file with 1, 3 and 8 experts per token, set with llama.cpp's `--override-kv llama.expert_used_count=int:K`.
- **`moedraw`**: 10,000 or more drawn tokens for each of the eleven cases.

`testnzort selfcheck` compares the numpy reference with the design after every case, for `k` = 1, 2, 3 and 8. The reference works token by token, so it has no grouping of rows by expert to get wrong.

## A second implementation

[`tools/transformers_moe.py`](../../tools/transformers_moe.py) loads the folder that `build --hf` writes in Hugging Face transformers' `MixtralForCausalLM` and compares the logits with the design after every routing case, for 1, 2, 3 and 8 experts per token. transformers 5.27.1 with PyTorch 2.16.0, in 32-bit floats on a CPU, gives the designed logits bit for bit in every case that the section on exactness says is exact, and is within 4e-7 on the faces' log-probabilities in the others.

The two implementations share little in this layer. transformers scores with `torch.topk` and loops over the experts, picking out each one's tokens; ggml sorts the scores and multiplies by all experts in one operation that groups the rows itself.

```sh
testnzort build --only moe --hf --out out
python tools/transformers_moe.py out/moe-qwen3-hf out/manifest.json      # needs torch and transformers
```

## What it does not show

- One router design: softmax over the experts, weights normalised over the chosen ones, SiLU-gated experts. Sigmoid gates, expert groups, a selection bias, shared experts and unnormalised weights (OLMoE, DeepSeek, Llama 4 and others) are other code paths.
- Hand-set weights in 32-bit floats. Quantized experts and expert caches on a GPU are not touched.
- The scores depend on the last token only, and attention does nothing here.
