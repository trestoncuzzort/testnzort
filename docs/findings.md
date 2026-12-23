# Findings

What the instruments have shown so far, with the commands to see each one again. Everything here was run on Linux x64 CPUs with llama.cpp's release build b13642 (commit b580dc116) unless a line says otherwise.

## 1. llama.cpp's server drops probability records for characters that span several tokens

**Known upstream:** [issue 31451](https://github.com/ggml-org/llama.cpp/issues/31451), reported 2026-10-31, open; a fix is proposed in [pull request 31244](https://github.com/ggml-org/llama.cpp/pull/31244). testnzort did not know about it. The mirror's check `mirror.records.user-unicode` failed on the first full run, and the search for the cause led to the issue.

**What happens.** A request with `logprobs: true` should return one record per generated token. When a character's bytes are spread over several tokens, the server holds text back until the character is complete, and it attaches only the last token's record to the text it then releases. The records of the earlier tokens are lost.

**How the mirror shows it.** The mirror reads its prompt back token by token, so the generated tokens are known in advance. For the user message `Zażółć gęślą jaźń, 日本語, 🧪 and a tab	here` the emoji ` 🧪` is three tokens (ids 11162, 100, 103 in the Qwen3 vocabulary). With `max_tokens: 256`:

- `usage.completion_tokens` is 256;
- `choices[0].logprobs.content` has 254 entries;
- the entry for the emoji has `"id": 103`, the id of its last token, and `"bytes": [32, 240, 159, 167, 170]`, the bytes of all three.

The generated text itself is right, and the same prompt through the raw completion endpoint with `return_tokens` returns all 256 ids. Only the records are lost.

```sh
.venv/bin/testnzort run --llama-server .cache/llama-b13642/llama-server --only mirror --receipt receipt.json
```

**Why it matters outside a test.** Anything that sums the returned log-probabilities to score a reply, or that lines the records up with tokens, is silently wrong for text with emoji or other characters that a tokenizer splits.

## 2. llama.cpp and transformers apply top-p and temperature in opposite orders

This is documented behaviour on both sides, not a bug. It is here because it is a difference in what one request means, and because the dice measures it in a few seconds.

Request: `temperature: 2, top_p: 0.9`, every other sampler off.

- **top-p first, then temperature** (llama.cpp's default sampler order): top-p keeps the seven most likely faces (their probabilities sum to 0.94; six would give 0.89), then the temperature flattens those seven.
- **temperature first, then top-p** (transformers' `generate`): the temperature flattens all ten faces first, after which eight are needed to reach 0.9.

| Same dice, same request | top-p first, then temperature | temperature first, then top-p |
|---|---|---|
| llama.cpp server b13642, 10,000 tokens | fits: p = 0.93 | refuted: p = 8e-149 |
| transformers 5.27.1 `generate`, 10,000 tokens | refuted: 699 tokens that this order makes impossible | fits: chi-square 5.5, p = 0.60 |

```sh
.venv/bin/testnzort build --hf
.venv/bin/testnzort run --llama-server .cache/llama-b13642/llama-server --only dice
python tools/transformers_order.py out/dice-qwen3-hf out/manifest.json     # needs torch and transformers
```

Someone who moves a setting such as `temperature 1.5, top_p 0.9` from one stack to the other gets a different distribution with the same numbers.

## 3. What passed

On b13642, 98 of 99 checks pass; the list is in the [README](../README.md#what-a-run-checks). Passing checks are findings too: on this build the sampler laws hold to within what 10,000 draws can resolve, the server's stated post-sampler probabilities match the laws to 2e-8, the chat prompts are rendered and tokenized exactly as the reference does for the four request shapes tried, parallel slots with the prompt cache on do not mix contexts, and the fifteen scripted Qwen3-format replies are parsed the same way streamed and non-streamed.
