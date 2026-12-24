# Findings

What the instruments have shown so far, with the commands to see each one again. Unless a line says otherwise, everything was run on Linux x64 CPUs with llama.cpp's release build b13642 (commit b580dc116) and the Qwen3 instruments.

## 1. llama.cpp's server drops probability records for characters that span several tokens

**Known upstream:** [issue 31451](https://github.com/ggml-org/llama.cpp/issues/31451), reported 2026-10-31, open; a fix is proposed in [pull request 31244](https://github.com/ggml-org/llama.cpp/pull/31244). testnzort did not know about it. The check `mirror.records.user-unicode` failed on the first full run, and the search for the cause led to the issue.

**What happens.** A request with `logprobs: true` should return one record per generated token. When a character's bytes are spread over several tokens, the server holds text back until the character is complete, and it attaches only the last token's record to the text it then releases. The records of the earlier tokens are lost.

**How it shows.** The model reads its prompt back token by token, so the generated tokens are known in advance. For the user message `Zażółć gęślą jaźń, 日本語, 🧪 and a tab	here` the emoji ` 🧪` is three tokens (ids 11162, 100, 103 in the Qwen3 vocabulary). With `max_tokens: 256`:

- `usage.completion_tokens` is 256;
- `choices[0].logprobs.content` has 254 entries;
- the entry for the emoji has `"id": 103`, the id of its last token, and `"bytes": [32, 240, 159, 167, 170]`, the bytes of all three.

The generated text is right. Without streaming, `/completion` with `return_tokens` returns all 256 ids; streamed, it returns 254, which the issue describes as well. Ollama 0.40.25 shows the same loss of records.

**Why it matters outside a test.** Anything that sums the returned log-probabilities to score a reply, or that lines the records up with tokens, is silently wrong for text with emoji or other characters that a tokenizer splits.

## 2. llama.cpp writes integers above 2⁶³ − 1 into the prompt as negative numbers

**Reported on 2026-12-24** as [issue 35803](https://github.com/ggml-org/llama.cpp/issues/35803), open. We found no earlier report in about twenty searches of the project's issues and pull requests. It is still there in b13689, the newest build that day. There, as in b13642, a `maximum` of exactly 9223372036854775808 is refused with HTTP 400 instead, because it becomes −2⁶³, which the code that turns the schema into a grammar uses to mean "no minimum".

**What happens.** A tool that declares `"maximum": 18446744073709551615`, the largest unsigned 64-bit integer, reaches the model as `"maximum": -1`. An earlier tool call with that argument is written into the prompt as `-1` too. Integers from 2⁶³ to 2⁶⁴ − 1 are affected. The request is accepted and nothing is logged. Python's Jinja, for which the chat templates are written, prints these integers unchanged.

**Cause.** The function that turns the request's JSON into template values (`from_json` in `common/jinja/value.cpp`) reads every integer as a signed 64-bit one.

**How it shows.** The check `mirror.prompt.large-integers` compares the rendered prompt with the reference, and `mirror.chat.large-integers` shows that the model received the changed number. Seven of the eight model families show it on this check. It was also reproduced with an ordinary model (Qwen3-0.6B). For tool definitions the first affected release is b7756, for the arguments of earlier calls b8227.

**How much it matters.** Little for most people: such large limits are rare in tool definitions. Where they occur, the model is told a limit that is wrong.

## 3. llama.cpp does not compose accented letters for Qwen's tokenizers

**Known upstream:** [pull request 30708](https://github.com/ggml-org/llama.cpp/pull/30708), open, adds it.

Qwen's tokenizer files ask for Unicode NFC normalization: `e` followed by a combining accent becomes the single character `é` before the text is split into tokens. llama.cpp stores that wish in the model file and applies it to one tokenizer family only, not to this one. A message that arrives with decomposed accents, as some text copied from file names on macOS does, reaches the model as other tokens than the model was trained on: `cafe` + accent becomes `[924, 1859, 53839]` instead of `[924, 58858]`. The check is `mirror.prompt.decomposed`.

## 4. llama.cpp and transformers apply top-p and temperature in opposite orders

This is a difference in what one request means, not a bug. llama.cpp documents its order; in transformers it follows from the code of `generate`. [lossless](https://github.com/audenvenn/lossless) had described it before.

Request: `temperature: 2, top_p: 0.9`, every other sampler off.

- **top-p first, then temperature** (llama.cpp's default sampler order): top-p keeps the seven most likely faces (their probabilities sum to 0.94; six would give 0.89), then the temperature flattens those seven.
- **temperature first, then top-p** (transformers' `generate`): the temperature flattens all ten faces first, after which eight are needed to reach 0.9.

| Same dice, same request | top-p first, then temperature | temperature first, then top-p |
|---|---|---|
| llama.cpp server b13642, 10,000 tokens | fits: p = 0.53 | refuted: p = 1.4e-149 |
| SGLang 1.0.1, 10,000 tokens | refuted: p = 6e-10 | fits: p = 0.26 |
| transformers 5.27.1 `generate`, 10,000 tokens | refuted: 699 tokens that this order makes impossible | fits: p = 0.60 |

```sh
.venv/bin/testnzort build --hf
.venv/bin/testnzort run --llama-server .cache/llama-b13642/llama-server --only draw
.venv/bin/pip install torch transformers
.venv/bin/python tools/transformers_order.py out/dice-qwen3-hf out/manifest.json
```

Someone who moves a setting such as `temperature 1.5, top_p 0.9` from one stack to the other gets a different distribution with the same numbers.

## 5. Other engines

Run on 2026-12-24 with the Qwen3 instruments, through each engine's OpenAI-style chat API only. vLLM and SGLang ran on an NVIDIA L4, the other two on a CPU.

| Engine | Probabilities and drawn tokens | Prompts and replies |
|---|---|---|
| vLLM 0.35.0 | no result, see below | 103 of 104 pass |
| SGLang 1.0.1, 16-bit weights | 10 of 10 pass | 106 of 106 pass |
| Ollama 0.40.25 | 7 of 8 pass | 94 of 104 pass |
| llama-cpp-python 0.3.38 | 9 of 10 pass | replies only: 32 of 77 pass, see below |

Checks that report without judging are not counted.

**vLLM.** The one failure is known upstream ([issue 45167](https://github.com/vllm-project/vllm/issues/45167), open): when a string argument of a tool call contains the text `</tool_call>`, the call is lost. The non-streamed reply returns it as plain text; the streamed one returns a call whose arguments break off in the middle, `{"code": "print(1) #`. On the dice we have no result. vLLM had not answered the first request when we stopped it, and we stopped every attempt less than four minutes after starting the server. In the attempt we looked into, it was compiling attention code. Given more time it may well answer. Its sampling is therefore unchecked.

**SGLang.** No failure. It does not start with 32-bit weights (one of its kernels lacks that type), so the expected probabilities were computed from the 16-bit values.

**vLLM and SGLang with thinking on.** With their `qwen3` reasoning parsers, a reply that has no `<think>` tag is returned as reasoning, not as content. That is a choice, and the checks ask for thinking to be off where the scripted reply has no reasoning.

**Both pass** the checks on large integers and on decomposed accents that llama.cpp fails (sections 2 and 3).

**Ollama.** It shows all three llama.cpp problems above. In addition:

- `n: 2` returns one choice, without an error.
- An earlier assistant turn with reasoning and a tool call reaches the model without the reasoning. Qwen3's own template keeps it there.
- The keys of a tool's parameters are written in another order (`required` before `properties`). The content is the same.

We have not looked into whether the last two are intended.

**llama-cpp-python.** Started without options for tool calling, its server hands back `<think>` blocks and tool calls as plain text. The text itself is the script in every case, so the 45 failures say what this mode does not do rather than that it computes wrongly. It also ignores `stream_options.include_usage`, and `n: 2` returns one choice, both without an error. The prompt checks were not run: with probabilities switched on it needs minutes for each request. Its server applies top-k 40, top-p 0.95, min-p 0.05, temperature 0.8 and a repeat penalty of 1.1 unless a request says otherwise, so a request that sets only the temperature is not sampled from the plain distribution.

**A choice in llama.cpp.** For the Qwen formats its server removes white space at the start of a plain reply; for LFM2.5 and Kimi K2 it keeps it. The checks do not judge this.

## 6. Bugs that were already fixed

21 bugs that llama.cpp has fixed are reproduced in [`retro/`](../retro): each case fails on the last available build before the fix and passes on the first one after it.

## 7. Do the checks notice faults?

A suite that passes everything would pass a correct engine too. [`tools/run_mutants.py`](../tools/run_mutants.py) puts a proxy between the suite and b13642, plants one fault at a time and looks for a check that fails with the fault and passes without it. The faults are the kind an engine could have: a sampler threshold slightly off, one wrong log-probability, a tool-call id repeated, a dropped line break, a missing `[DONE]`.

Of 102 planted faults, 101 were caught (2026-12-24; the table is [planted-faults.json](planted-faults.json), with the check that caught each). The missed one draws tokens at temperature 0.72 while the stated probabilities use 0.7. No probability then changes by more than 0.9 percentage points, which 10,000 draws cannot tell from chance; the same fault in the stated probabilities is caught at once.

The suite as it was the day before caught 55 of 102, on almost the same list. Many of the present checks were written to close those gaps, so the number says how well the known gaps are closed, not how many unknown ones are left.

The planted faults change requests and replies. They do not reach into the engine, so faults in its arithmetic, its cache or its kernels are not covered by this test.
