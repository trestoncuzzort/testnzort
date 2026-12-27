# On a graphics card

llama.cpp on a card, with Vulkan and with CUDA, and vLLM's sampling. Everything here was measured on 2026-12-27 on one card, an NVIDIA GeForce RTX 5050 Laptop GPU with 8 GB, with llama.cpp b13642, vLLM 0.35.0 and the Qwen3 instruments unless a line says otherwise.

## llama.cpp

```sh
testnzort run --llama-server PATH/llama-server --gpu-layers 999 --known known/llama.cpp-b13642.json
```

`--gpu-layers N` is llama-server's `-ngl`; 999 puts every layer on the card, and a draft model gets the same number. Without the option the number comes from the environment variable `TESTNZORT_GPU_LAYERS`, which the [self-test](../README.md#test-your-llamacpp-in-one-line) uses too.

llama-server also starts, without an error, when it finds no usable card. So the suite reads each server's log and stops with an error if the layers are not on the card. The receipt holds what the servers reported, under `engine.offload`.

| Build | Qwen3, whole suite | Seven other families, dice and walk | Layers on the card |
|---|---|---|---|
| CPU | 590 passed, 18 known failures | not part of this comparison | none |
| Vulkan | 590 passed, the same 18 | no failure | all, in all 64 server starts |
| CUDA | 590 passed, the same 18 | no failure | all, in all 64 server starts |

These runs were made before the 27 checks for the [23 findings of the search](findings.md#a-search-for-new-faults-in-llamacpp) were added; those have not been run on a card.

No check changes its verdict between the CPU and the card, and no tolerance is wider. The probabilities stated for the dice are the same to the last digit. One thing stays in the computer's own memory: llama.cpp keeps a buffer of 0.58 MiB for a LoRA adapter there.

### Fewer bits for several tokens at once

On this card llama.cpp multiplies matrices of 32-bit floats with about 11 significant bits instead of 24 when it works on several tokens at once. With CUDA that starts at 4 tokens. With Vulkan 4 tokens are still exact and 8 are not; 5 to 7 were not measured. It is deliberate. CUDA uses the card's TF32 format; a pull request for a build option without it ([26112](https://github.com/ggml-org/llama.cpp/pull/26112)) and one that changes how the numbers are rounded to it ([33949](https://github.com/ggml-org/llama.cpp/pull/33949)) were both closed without being merged. Vulkan uses 16-bit floats.

Only the [mixture-of-experts instrument](instruments.md#moe) is fine enough to show it, because its gate matrix has entries that need up to 15 bits. Probabilities there move by up to 0.5 % of their value. A tolerance that wide could hide a real routing fault: some of the near ties move a probability by less than that.

So the tolerance stays, and on a card a second law is accepted beside the exact one. It is calculated from the design as well, with the gate matrix rounded to 11 bits, or the matrix and the scores. A record that lies between the two laws fails. `moe.gate-precision` says how many records followed a second law: 58 of 2,695 with CUDA and 51 with Vulkan. On a CPU only the exact law is accepted.

What this gives up: on a card these checks cannot tell llama.cpp's deliberate rounding from a fault of exactly the same size.

Six planted faults that the experts' checks catch were run with CUDA, every layer on the card, and on the CPU. All six are caught on both, by the same checks: 22, 19, 18, 11, 2 and 10 of the 29 judged ones fail. With a fault planted, the second law accepted no record that it had not accepted without one.

### What it does not show

The instruments are small, and built so that their arithmetic is exact or has wide margins. A kernel that is wrong only on large matrices, long batches or quantized weights would still pass. No card of another maker was tried, and no other model of card.

## vLLM's sampling

vLLM 0.35.0 never answers a request for the dice or the walk as they are built. On a card, its code that writes the KV cache loops for ever when `heads × head size` is below 32, and these two instruments have one head of 16. This is known ([issue 76009](https://github.com/vllm-project/vllm/issues/76009)) and fixed on vLLM's main branch; the source of release 0.36.0 still has the loop. The suite gives up after 300 seconds (`TESTNZORT_TIMEOUT`), names the issue and the tool below, and does not try the engine again.

A copy with a head of 32 avoids it. All attention weights of the dice and the walk are zero, so the width of the head changes nothing that is computed, and the designed law stays the same. [`tools/widen_head.py`](../tools/widen_head.py) makes the copy, and refuses a model where that is not so.

```sh
testnzort build --hf
python tools/widen_head.py out/dice-qwen3-hf out/dice-qwen3-hf32
vllm serve out/dice-qwen3-hf32 --dtype float32 --max-model-len 4096 --kv-cache-memory-bytes 67108864 --gpu-memory-utilization 0.4 --max-num-seqs 8 --enforce-eager --max-logprobs 20 --reasoning-parser qwen3
testnzort run --url http://127.0.0.1:8000 --engine vllm --only dice,draw --known known/vllm-0.35.0.json
```

The walk is served the same way, from `out/walk-qwen3-hf32`, and tested with `--only walk`. It goes through `/v1/completions`, with token ids in both directions.

[`tools/vllm_sampling.py`](../tools/vllm_sampling.py) holds the checks that only vLLM needs. `stated` wants a server started with `--logprobs-mode processed_logprobs`. `unseeded` was run twice, with `VLLM_USE_FLASHINFER_SAMPLER` set to 0 and to 1 for the server.

```sh
python tools/vllm_sampling.py http://127.0.0.1:8000 unseeded
```

| Checks | Result |
|---|---|
| `dice,draw`: stated probabilities; draws under temperature, top-k, top-p and min-p; seeds; `n` | 10 of 11 pass; the failure is known, see below |
| `walk`: greedy steps, prompt probabilities, draws, parallel requests | 4 of 4 pass |
| `stated`: probabilities after the samplers, for temperature, top-k, top-p, min-p, chains, logit bias and three penalties | 35 of 35 pass, largest difference 2.0e-07 |
| `unseeded`, vLLM's own sampler: draws without a request seed | 7 of 7 pass |
| `unseeded`, FlashInfer's combined top-k and top-p sampler | 7 of 7 pass |

The expected values are the design of the instruments and vLLM's documented meaning of its options. vLLM applies the temperature before the cuts; llama.cpp's default order is [the other way round](findings.md#llamacpp-and-transformers-apply-top-p-and-temperature-in-opposite-orders).

### A drawn token can push a likelier one off the list

**Known upstream:** [issue 72314](https://github.com/vllm-project/vllm/issues/72314), open, with a fix proposed in [pull request 76815](https://github.com/vllm-project/vllm/pull/76815). The check is `dice.reported.short-list`.

OpenAI's definition of `top_logprobs` names no order, so the suite holds each engine to [its own](instruments.md#the-list-of-alternatives): for vLLM the drawn token first, then the others by probability. vLLM keeps to that. But it puts the drawn token in front first and cuts the list to the number asked for afterwards, so a drawn token that is not among the most likely takes the place of one that is. With `top_logprobs: 2`, when the dice draws `2`, the reply lists `2, 0`; the two most likely tokens are `0, 1`. OpenAI defines the list as the most likely tokens.

Not tried: vLLM with 16-bit weights, with the other families, without `--enforce-eager`, or on several cards.
