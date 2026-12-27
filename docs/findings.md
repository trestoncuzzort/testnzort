# Findings

What the instruments have shown so far, with the check or the command that shows each one again. Unless a line says otherwise, everything was run on Linux x64 CPUs with llama.cpp's release build b13642 (commit b580dc116) and the Qwen3 instruments.

| Finding | Kind | Upstream |
|---|---|---|
| [llama.cpp: probability records are lost](#llamacpp-probability-records-are-lost-for-characters-that-span-several-tokens) | defect, known; a part of it found here | [issue 31451](https://github.com/ggml-org/llama.cpp/issues/31451), open; the streamed part not reported as of 2026-12-27 |
| [llama.cpp: very large integers turn negative](#llamacpp-very-large-integers-reach-the-prompt-as-negative-numbers) | defect, found here | [issue 35803](https://github.com/ggml-org/llama.cpp/issues/35803), open |
| [llama.cpp: accents are not composed](#llamacpp-accented-letters-are-not-composed-for-qwens-tokenizers) | defect, known | [pull request 30708](https://github.com/ggml-org/llama.cpp/pull/30708), open |
| [llama.cpp: a sliding-window checkpoint is one position short](#llamacpp-a-restored-sliding-window-checkpoint-can-be-one-position-short) | defect, found here | not reported to llama.cpp as of 2026-12-27 |
| [llama.cpp: with `--swa-full` a restored state lacks cells](#llamacpp-with---swa-full-a-restored-state-lacks-cells) | defect, known | [comment on pull request 28873](https://github.com/ggml-org/llama.cpp/pull/28873#issuecomment-5672798523), unanswered; [pull request 34469](https://github.com/ggml-org/llama.cpp/pull/34469), open |
| [llama.cpp: with `--swa-full` slots take each other's cells](#llamacpp-with---swa-full-slots-in-one-cache-take-each-others-cells) | defect, found here | not reported to llama.cpp as of 2026-12-27 |
| [llama.cpp: 23 more from a search](#a-search-for-new-faults-in-llamacpp) | 21 defects and 2 errors in its README, found here | not reported to llama.cpp as of 2026-12-27 |
| [llama.cpp: cache reuse on a hybrid model](#llamacpp-cache-reuse-on-a-hybrid-model-goes-on-from-the-wrong-state) | defect, known | [pull request 34757](https://github.com/ggml-org/llama.cpp/pull/34757), open |
| [llama.cpp: two ways to switch adapters off do not](#llamacpp-two-ways-to-switch-adapters-off-do-not) | defect, known | [issue 28674](https://github.com/ggml-org/llama.cpp/issues/28674), closed as stale; [pull request 28707](https://github.com/ggml-org/llama.cpp/pull/28707), open |
| [top-p and temperature in opposite orders](#llamacpp-and-transformers-apply-top-p-and-temperature-in-opposite-orders) | difference | documented |
| [llama.cpp on a graphics card: 11 bits in place of 24](graphics-cards.md#fewer-bits-for-several-tokens-at-once) | difference, deliberate | [pull request 26112](https://github.com/ggml-org/llama.cpp/pull/26112), closed |
| [vLLM on a graphics card: no answer with a narrow head](graphics-cards.md#vllms-sampling) | defect, known | [issue 76009](https://github.com/vllm-project/vllm/issues/76009), fixed on the main branch |
| [vLLM: a drawn token pushes a likelier one off the list](graphics-cards.md#a-drawn-token-can-push-a-likelier-one-off-the-list) | defect, known | [issue 72314](https://github.com/vllm-project/vllm/issues/72314), open |
| [other engines](#other-engines) | 25 causes, each with its kind | in [engines.md](engines.md) |

## llama.cpp: probability records are lost for characters that span several tokens

**Known upstream:** [issue 31451](https://github.com/ggml-org/llama.cpp/issues/31451), reported 2026-10-31, open; a fix is proposed in [pull request 31244](https://github.com/ggml-org/llama.cpp/pull/31244). The check is `mirror.records.user-unicode`.

**What happens.** A request with `logprobs: true` should return one record per generated token. When a character's bytes are spread over several tokens, the server holds text back until the character is complete, and it attaches only the last token's record to the text it then releases. The records of the earlier tokens are lost.

**How it shows.** The model reads its prompt back token by token, so the generated tokens are known in advance. For the user message `Zażółć gęślą jaźń, 日本語, 🧪 and a tab	here` the emoji ` 🧪` is three tokens (ids 11162, 100, 103 in the Qwen3 vocabulary). With `max_tokens: 256`:

- `usage.completion_tokens` is 256;
- `choices[0].logprobs.content` has 254 entries;
- the entry for the emoji has `"id": 103`, the id of its last token, and `"bytes": [32, 240, 159, 167, 170]`, the bytes of all three.

The generated text is right. Without streaming, `/completion` with `return_tokens` returns all 256 ids; streamed, it returns 254, which the issue describes as well. Ollama 0.40.25 shows the same loss of records.

**In a streamed chat more are lost.** There a token also loses its record when the reply parser drops its text: the `</think>` tag, or the line breaks around it. With an ordinary Qwen3-0.6B on b13642, a reply of 121 tokens came with 116 records, and the same request without streaming gave 135 for 136 tokens. The server attaches a record to the change a token makes in the parsed message, and these tokens make none. This part is not reported to llama.cpp as of 2026-12-27. Pull request 31244 may cover it; that was not tested. The suite has no check for this part yet.

**Why it matters outside a test.** Anything that sums the returned log-probabilities to score a reply, or that lines the records up with tokens, is silently wrong for text with emoji or other characters that a tokenizer splits.

## llama.cpp: very large integers reach the prompt as negative numbers

**Reported on 2026-12-24** as [issue 35803](https://github.com/ggml-org/llama.cpp/issues/35803), open. We found no earlier report in about twenty searches of the project's issues and pull requests. It is still there in b13689, the newest build that day. There, as in b13642, a `maximum` of exactly 9223372036854775808 is refused with HTTP 400 instead, because it becomes −2⁶³, which the code that turns the schema into a grammar uses to mean "no minimum".

**What happens.** A tool that declares `"maximum": 18446744073709551615`, the largest unsigned 64-bit integer, reaches the model as `"maximum": -1`. An earlier tool call with that argument is written into the prompt as `-1` too. Integers from 2⁶³ to 2⁶⁴ − 1 are affected. The request is accepted and nothing is logged. Python's Jinja, for which the chat templates are written, prints these integers unchanged.

**Cause.** The function that turns the request's JSON into template values (`from_json` in `common/jinja/value.cpp`) reads every integer as a signed 64-bit one.

**How it shows.** The check `mirror.prompt.large-integers` compares the rendered prompt with the reference, and `mirror.chat.large-integers` shows that the model received the changed number. Seven of the eight model families show it on this check. It was also reproduced with an ordinary model (Qwen3-0.6B). For tool definitions the first affected release is b7756, for the arguments of earlier calls b8227.

**How much it matters.** Little for most people: such large limits are rare in tool definitions. Where they occur, the model is told a limit that is wrong.

## llama.cpp: accented letters are not composed for Qwen's tokenizers

**Known upstream:** [pull request 30708](https://github.com/ggml-org/llama.cpp/pull/30708), open, adds it.

Qwen's tokenizer files ask for Unicode NFC normalization: `e` followed by a combining accent becomes the single character `é` before the text is split into tokens. llama.cpp stores that wish in the model file and applies it to one tokenizer family only, not to this one. A message that arrives with decomposed accents, as some text copied from file names on macOS does, reaches the model as other tokens than the model was trained on: `cafe` + accent becomes `[924, 1859, 53839]` instead of `[924, 58858]`. The check is `mirror.prompt.decomposed`.

## llama.cpp: a restored sliding-window checkpoint can be one position short

**Found with the window instrument. Not reported to llama.cpp as of 2026-12-27**; a search of its issues and pull requests found no report of it.

**What happens.** For models with sliding-window attention the server keeps checkpoints of the cache, so that it can go back to a place where two prompts part. After it has gone back, it evaluates from one position earlier than the check of the checkpoint's range assumed. The windowed layers then miss the oldest position they should see. The reply is computed without it, and nothing is reported. Each further return to the same place loses one more.

**How it shows.** The check `window.branch` uses default settings, one slot and one request at a time. Five prompts share 300 tokens and end in 15 of their own; from the third on, an unrelated prompt comes in between. The window is 32.

| Prompt | Tokens reused | First position evaluated | Oldest position it must see | Oldest one in the cache | Reply |
|---|---|---|---|---|---|
| 3 | 299 | 299 | 268 | 268 | right |
| 4 | 298 | 298 | 267 | 268 | token 59 is wrong |
| 5 | 297 | 297 | 266 | 268 | tokens 58 and 59 are wrong |

Token 59 of the reply to prompt 4 should be `prompt[267]` and is `prompt[268]`. The expected value follows from [the construction](instruments.md#window): the reply reads 31 + 44 + 31 = 106 places back. The numpy reference and transformers' `Olmo3ForCausalLM` agree with it. The engine contradicts itself as well: with `cache_prompt: false` the same server gives the right reply.

**Controls.** `window.branch` passes with `--swa-full`, in two runs on each of b13642 and b13729; from the third prompt on the server then reuses nothing and evaluates the whole prompt. A longer sequence of the same kind is also answered right with `--ctx-checkpoints 0`, again in two runs on each build. These controls are about this sequence only; after others a server with `--swa-full` can give wrong replies ([next section](#llamacpp-with---swa-full-a-restored-state-lacks-cells)).

**Cause.** `get_reuse` in `tools/server/server-slot-sched.cpp` tests a checkpoint against the position after the shared start (`pos_min_thold`), then starts at the checkpoint's last position, which is one lower (`res.pos_next`). With only this function replaced in the b13642 binary, an unchanged copy gives the wrong replies and each of three small changes to it gives the right ones.

**Where.** The first release with it is b11669; b11662 is right. [Pull request 30580](https://github.com/ggml-org/llama.cpp/pull/30580), one of the seven commits between them, changed this test. It is in b13642, in all eight tokenizer families, and in b13729.

**How much it matters.** What is shown is that the engine computes something else than it should, on a model built to make that visible. On a real one, Gemma 3 270M with a window of 512, no effect could be told from rounding: with up to 31 positions missing, the probabilities of the first reply token moved by at most 0.0011 in 16-bit weights and 0.051 in 8-bit ones, and rounding alone moves them by up to 0.0034 and 0.041.

## llama.cpp: with `--swa-full` a restored state lacks cells

**Known upstream:** a [comment of 2026-09-15 on pull request 28873](https://github.com/ggml-org/llama.cpp/pull/28873#issuecomment-5672798523) describes it, with the cause and a one-line fix. Nobody had answered it by 2026-12-27.

**What happens.** `--swa-full` makes the server keep the whole history of the sliding-window layers, so that it can go back to any place in a prompt. When it saves a prompt's state, to its cache in memory or to a slot file, it still leaves out the cells (the entries of single tokens) that the state's last position no longer sees. When it takes the state up again, it treats it as whole. A request that goes back by fewer tokens than the window is then computed without the oldest positions it should see, and nothing is reported. Regenerating a reply, editing the last question and branching a chat are such requests. Going on with a chat is not.

**How it shows.** One slot, a window of 32: a prompt of 140 tokens, a first reply, another prompt, then the request in the table.

| Check | First reply, tokens | Then | Tokens reused | Reply |
|---|--:|---|--:|---|
| `window.swa-full.ram.again` | 20 | the first prompt again | 139 | 38 of 107 tokens are wrong |
| `window.swa-full.ram.branch` | 1 | a prompt that leaves the first after 120 tokens | 120 | 30 of 107 are wrong |
| `window.swa-full.file.again` | 20 | the first prompt again, from a slot file | 139 | 38 of 107 are wrong |

Each wrong reply equals, token for token, the one [the construction](instruments.md#window) gives for a state that holds only its last 32 windowed cells.

**Controls.** The reply is right after a first reply of one token (nothing is missing) or of 32 (the server refuses the state), with nothing in between, when the chat goes on, with `cache_prompt: false`, and without `--swa-full`.

**Cause.** `state_write` in `src/llama-kv-cache.cpp` leaves out every cell outside the window of the state's last position. With the option the server sets its own window size to 0, and so never sees that cells are missing. With only this function replaced in the b13642 binary, an unchanged copy still gives the wrong replies, and one that leaves cells out only of partial states gives the right ones.

**Where.** b13642, in all eight tokenizer families, and b13729. On b13642 the checks give the same verdicts on Linux x64, Linux arm64, macOS and Windows ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52126975083)). The comment names [pull request 23981](https://github.com/ggml-org/llama.cpp/pull/23981) as the origin; we did not repeat that.

**A fix.** [Pull request 34469](https://github.com/ggml-org/llama.cpp/pull/34469), open, describes only lost reuse. Built once from its head (d7490f0a), on the CPU, it gave the right reply in all 14 cases tried of this fault and its controls, and still reused the state. Not checked: its base commit without the change, the separate cache class of `hy-v4-flash` and `dots3note`, and the one-line fix from the comment, which is another change.

**How much it matters.** It can change real replies. With Gemma 3 270M in 16-bit weights and its window of 512, 20 chats with prompts of about 530 tokens were asked again after another prompt, and the first 40 tokens were compared with `cache_prompt: false`:

| | Replies changed | Largest change of a first-token probability |
|---|--:|--:|
| b13642 | 16 of 20 | 0.60 (median 0.087) |
| b13642 with every cell saved | 0 of 20 | 0.0021 |
| pull request 34469 | 0 of 20 | 0.0021 |
| nothing restored, rounding alone | 0 of 20 | 0.0012 |

After a first reply of 40 tokens 1 of 4 changed, after longer ones 15 of 16. Gemma 3 1B in 8-bit weights gave no clear answer: 5 of 5 changed, but so did 3 of 5 with every cell saved. The option is off by default.

## llama.cpp: with `--swa-full` slots in one cache take each other's cells

**Not reported to llama.cpp as of 2026-12-27**; four searches of its issues and pull requests found no report of wrong replies.

**What happens.** When several slots share one cache, the search for free cells (`find_slot`) counts another slot's cells outside the window as free, also with `--swa-full`. The server then reuses that slot as if it were complete. No state is saved or restored here, and saving every cell does not help.

**How it shows.** Two slots with `--kv-unified --cache-ram 0 --swa-full` and the window instrument: slot 0 gets 140 tokens, slot 1 gets 200, slot 0 a new prompt of 160, then slot 1 its first 30 tokens and 9 new ones. 21 of the 90 reply tokens are wrong, as the construction predicts for 20 taken cells, in two runs on each of b13642 and b13729. Right are `--no-kv-unified`, no `--swa-full`, and a new prompt that fits in the freed cells. With the default four slots it is hidden, because idle slots are saved and cleared, and shows again with `--cache-ram 0`. It was not tried on a real model, and the suite has no check for it yet.

**A fix.** A build of [pull request 34469](https://github.com/ggml-org/llama.cpp/pull/34469), open, gave right replies in all 14 cases of this fault and its controls, twice, with the reuse kept. It describes the recycling of cells as lost reuse only. The one-line fix for the [section before](#llamacpp-with---swa-full-a-restored-state-lacks-cells) does not reach this one.

## A search for new faults in llama.cpp

On 2026-12-27 the instruments were used for a search, area by area: samplers, grammars, tool calls, streaming, tokenizers, templates, the cache and the other APIs. 37 candidates were then given to a second check, which tried to refute each one, on b13642 and b13729, nearly always with two runs on each. 23 stood and are listed here; two of those are errors in the text of the server's README. 14 fell: 11 were too weak, because nothing written settles the right value or the effect is too slight, one is intended, and two are covered by open reports or pull requests. The window checkpoint above was checked in the same way and is not counted.

All 23 are in both builds. Most were also seen with the ordinary Qwen3-0.6B. For GLM-4.7, gpt-oss, Qwen2.5 and Mistral Nemo the publisher's template was used with the weights of Qwen3-0.6B, so the effect on those models' own answers was not measured. The searches for earlier reports were by keyword; a report in other words may exist.

**None of the 23 is reported to llama.cpp as of 2026-12-27.** Each has a check of its own, four of them two, so the suite fails for all 23 on b13642 ([`findings.py`](../src/testnzort/findings.py)). For each there is also a control, a check close to it that passes, for example `1e-7` beside `1e-07`. The two mean different things: the third column is the definition, the last one what the check gets, for Qwen3 unless it names another family.

Two forms have no check, because the suite does not carry those templates: Qwen2.5 losing its default system prompt and Mistral Nemo refusing its own call id. For both the table names the form that has one.

**Sampling and probabilities**

| What a user sees | Smallest request that shows it | The right value, and by what | Since | Check, and what it gets |
|---|---|---|---|---|
| **No log probabilities** for a chat request that asks for them without alternatives | `"logprobs": true, "top_logprobs": 0` | One record per token with an empty list of alternatives. OpenAI's API specification allows 0 to 20 for `top_logprobs` | b9707; b9704 is right | `actor.logprobs.top-0`: no `logprobs` field, and no records in the stream either. With 1 all records are there |
| **Mirostat 1 and 2 aim at another surprise than the one asked for** when they cut off tokens | `"mirostat": 2, "mirostat_tau": 2.0` on the dice: 2.37 bits on average under the model's own distribution, not 2.0 | The surprise under the model's own distribution ([paper](https://arxiv.org/abs/2007.14966), definition 1, and its authors' code). The server takes it after the cut | since mirostat came in, 2023, from reading; seen in b7750 | `dice.mirostat-1.second-step`, `dice.mirostat-2.second-step`: 8 and 5 of 8 second steps are wrong, each explained by the surprise after the cut. The first step is right |
| **Mirostat with a grammar drifts off its target** | the same with `"grammar": "root ::= [1-9]+"`: 2.25 bits, against 2.01 without a grammar, both in the server's own measure (after the cut) | One update for each word of the text (the paper's algorithm 2). The server also updates for draws that the grammar then rejects. The paper has no grammar in it; that a rejected draw is no word of the text is our reading | in b7750; the first build was not looked for | `dice.mirostat-2.grammar`: 8 of 12 first cuts moved, each where the grammar had refused a `0`. A grammar that refuses nothing leaves the cut alone |

An example of the first rule, version 1 with a target of 2.2 bits: the token `1` has 2.32 bits under the model and 1.32 after the cut, so the next step should keep two tokens and keeps three. In version 2, the 5 wrong steps of 8 are those in which the two rules give different cuts.

With Qwen3-0.6B the two mirostat rules were shown step by step, but a missed average was not: at the default target of 5 this model is hardly ever cut, and at low ones it repeats itself.

**Schemas and grammars**

| What a user sees | Smallest request that shows it | The right value, and by what | Since | Check, and what it gets |
|---|---|---|---|---|
| **A number changes its value**: `1e-07` comes back as `1e-0`, which is 1 | a schema of `{"type": "number"}` and a model that writes `1e-07` | `1e-07` is a JSON number (RFC 8259, section 6), so the schema admits it. The grammar made from the schema allows no digit after a leading zero in the exponent | in b7681, the oldest build tried | `schema.number.exponent-07`, in all families; `actor.number.exponent-07`, the same in a tool call, not in LFM2.5, whose tool calls have a rule of their own. Depending on the family the reply ends as `1e-0`, `1e-16`, `1e-32` or `1e-37`. `1e-7` is right |
| **Invalid JSON, or another value**, where a `pattern` contains a quote or a backslash | `"json_schema": {"type": "string", "pattern": "^[0-9]\"$"}` gives `"1""` | `"1\""`: both characters must be escaped in JSON (RFC 8259, section 7). [Issue 35886](https://github.com/ggml-org/llama.cpp/issues/35886) is about other characters in the same function | not looked for | `schema.pattern.quote`: `"1"2"`, not JSON; `schema.pattern.backslash`: `"1\n"`, JSON for another text. The same two texts as a `const` are right |
| **gpt-oss: HTTP 500** for a tool whose parameter may be null | a parameter `{"type": "string", "enum": ["a", "b", null]}` | A rendered prompt: elements of an `enum` may be null (JSON Schema 2020-12, validation, 6.1.2) | b7756 (commit c15395f73); b7755 is right | `mirror.tool-schema.enum-null`. llama.cpp's template engine cannot join `null` with the other values |
| **gpt-oss: HTTP 500** for a tool whose parameter accepts anything | a parameter with the schema `true` | The prompt that `{}` gives, which means the same (JSON Schema 2020-12, core, 4.3.2) | b7756; before that HTTP 400 | `mirror.tool-schema.true`. With `{}` the prompt is right |

**Replies**

| What a user sees | Smallest request that shows it | The right value, and by what | Since | Check, and what it gets |
|---|---|---|---|---|
| **The end of a streamed reply is missing** when the token limit falls inside a possible stop string | `"n_predict": 3, "stop": [" six seven"], "stream": true` where the model counts on: ` four five` | ` four five six`, as without streaming. Only the stopping word is left out of the text (server README), and it never came | in b7681, the oldest build tried | `actor.limit.held-text`: with the stop string `STOPPED`, `one two three STOP` arrives as `one two three` |
| **A stop string is missed** when it ends in a space and an emoji follows | `"stop": [" > "]` where the model writes ` animal > 🦙 llama` | The reply ends before the stop string (server README, `stop`) | in b7681, the oldest build tried | `actor.stop.split-character`: `"\n- "` does not stop `List:\n- 🦙 llama`; it does with a word there. Many tokenizers put the space and the first bytes of the emoji into one token |
| **Raw `<think>` tags as the answer** when the parsed message is empty | `"max_tokens": 4` where the model begins with an empty think block | Empty text, as in the stream. By the README only `--reasoning-format none` leaves thoughts in `content` | in b7681, the oldest build tried | `actor.empty-message.plain`: the markers of the family's own format. Not in Qwen3-Coder, whose format has none |
| **The start of the answer comes twice**: a reply that continues an assistant message repeats that message, but the stream does not | a last message `{"role": "assistant", "content": "The capital of France is"}` | Only the new text. The field `echo` decides this and is false by default; it has no effect on the whole reply | b9200; b9198 is right | `api.chat.prefill-whole`, `api.messages.prefill-whole`: `The answer is 42.` in place of ` is 42.` |
| **Part of the reply is kept at every context shift** when `n_keep` is larger than the prompt | `"n_keep": 100` with a prompt of 10 tokens and a reply longer than the context | At most the prompt is kept (server README). `llama-completion` limits the value to the prompt | not looked for | `state.n-keep.more`: the first 100 tokens stay, 90 of them from the reply |

**Prompts**

| What a user sees | Smallest request that shows it | The right value, and by what | Since | Check, and what it gets |
|---|---|---|---|---|
| **Qwen3: the text `</s>` turns into a control token**; Qwen3-0.6B then cannot repeat `<s>old price</s> new price` | `/tokenize` with `<s>old</s> new` gives `[44047, 29, 813, 128247, 501]` | `[44047, 29, 813, 522, 82, 29, 501]`: `</s>` is no special token in the publisher's `tokenizer.json` | b8110 (commit 237958db3); b8109 is right | `mirror.text.closing-s-tag`, in Qwen3, Qwen3-Coder and Kimi K2. `<b>old</b> new` is right |
| **A stray `</think>` in the answer** after an assistant message with empty text | `{"role": "assistant", "content": ""}` as the last message | A prompt that ends in the assistant's header, as for any other prefill (server README and the server's own test). The header is missing | b9200 (commit 39cf5d619); b9198 is right | `mirror.prefill.empty`, in all families: the prompt ends after the user's turn |
| **GLM-4.7: the model does not see a tool's result** | a `tool` message with `"content": [{"type": "text", "text": "12:30"}]` | The text in the prompt: OpenAI's specification allows text parts in tool messages. The prompt has an empty `<tool_response>` | b10837 (commit 5202104b5); b10835 is right | `mirror.tool-result.parts`. It asks only that the text is in the prompt, because no definition says how a list is printed. As a string the result arrives |
| **GLM-4.7: extra think tags** before a prefilled answer with thinking off | `enable_thinking` false and an assistant message last | `</think>`, as the publisher's template writes it. The prompt has `</think><think></think>` | b9200 (commit 39cf5d619); b9198 is right | `mirror.prefill.no-thinking`. Whether the model's answers change was not measured |

**The other APIs, and the README**

| What a user sees | Smallest request that shows it | The right value, and by what | Since | Check, and what it gets |
|---|---|---|---|---|
| **`/v1/messages`: a document is ignored** and the model answers as if there were none | a `document` block in a user message: as many input tokens as without it | The text in the prompt, since Anthropic's reference lists the block, or an error, as `/v1/responses` gives for files | not looked for | `api.messages.document`: 12 prompt tokens where the text needs at least 20, and HTTP 200. An error would pass the check |
| **`/v1/messages`: a schema is ignored** and the reply is free text | `output_config.format` with a JSON schema | JSON that fits it (Anthropic's reference), or an error. It may be called a missing feature; the same gap for `effort` was fixed as a bug | not looked for | `api.messages.schema`: `00000000` in place of `"7"`. The same schema in the `text.format` of `/v1/responses` is followed. Not judged for gpt-oss and LFM2.5, where the dice's text does not fit the reply format |
| **`/v1/responses`: the default system prompt is lost**, or an empty system turn is added | `"instructions": null`: 14 input tokens in place of 30 with Qwen2.5's template | The prompt without the field: OpenAI's specification allows null, and `/v1/messages` treats `"system": null` that way | not looked for | `api.responses.instructions-null`: 17 prompt tokens in place of 12; with Kimi K2, whose template has a system prompt of its own, 46 in place of 61. gpt-oss and LFM2.5 are right |
| **`/v1/responses`: the server refuses its own tool call id** on the next turn, with Mistral Nemo's template | a tool call, and its result sent back with the `call_id` the server gave | The id the model wrote. The server puts `call_` before it, and the template takes ids of nine characters only | not looked for | `api.responses.call-id`, in Kimi K2, the only one of the eight families in which the model writes the id: `call_functions.get_weather:0` in place of `functions.get_weather:0`, so on the next turn the model reads an id it did not write. `/v1/messages` returns the model's own |
| **`/v1/responses`: HTTP 400** for a history that holds a refusal | an assistant message with a `refusal` part | The part is accepted, as OpenAI's specification has it. Only a history from another provider contains one | not looked for | `api.responses.refusal` |
| **The server's README is wrong** about two defaults of `/v1/messages` | a request without `temperature` and `top_p`: 0.8 and 0.95 are used | The README says 1.0 and 1.0. The text is what should change | not looked for | `api.messages.readme-defaults`. Not judged for gpt-oss |
| **The server's README is wrong** about `tokens_cached` | a first prompt of 5 tokens and a reply of 8: the field says 12 | 0 by the README's sentence, which speaks of tokens reused from the prompt. The field counts the tokens in the slot | not looked for | `actor.readme.tokens-cached`: 47 on a new prompt of 40 tokens with a reply of 8. `timings.cache_n` is what the sentence describes |

**The controls**

Each passes in every family where it applies ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52147723554)). The last one, `actor.cache-counts`, passes there too; what it did [among the planted faults](#do-the-checks-notice-faults) was a mistake of the check.

| Check that fails | Control that passes |
|---|---|
| `dice.mirostat-1.second-step`, `dice.mirostat-2.second-step` | `dice.stated.mirostat-1`, `dice.stated.mirostat-2` |
| `dice.mirostat-2.grammar` | `dice.mirostat-2.wide-grammar` |
| `schema.pattern.quote`, `schema.pattern.backslash` | `schema.const.quote`, `schema.const.backslash` |
| `schema.number.exponent-07`, `actor.number.exponent-07` | `schema.number`, `actor.number-argument` |
| `actor.logprobs.top-0` | `actor.logprobs.top-1` |
| `actor.empty-message.plain` | `actor.markers-only`, `actor.markers-and-text` |
| `actor.stop.split-character` | `actor.stop.whole-character`, `actor.stop.list` |
| `actor.limit.held-text` | `actor.stop.absent` |
| `mirror.tool-result.parts` | `mirror.tool-result` |
| `mirror.prefill.empty` | `mirror.prefill` |
| `mirror.prefill.no-thinking` | `mirror.prompt.no-thinking` |
| `mirror.tool-schema.enum-null` | `mirror.tool-schema.enum` |
| `mirror.tool-schema.true` | `mirror.tool-schema.empty` |
| `mirror.text.closing-s-tag` | `mirror.text.html` |
| `api.chat.prefill-whole`, `api.messages.prefill-whole` | `api.chat.prefill-stream`, `api.messages.prefill-stream`, `api.chat.prefill-echo` |
| `api.messages.document` | `api.messages.text-blocks` |
| `api.messages.schema` | `api.responses.schema` |
| `api.responses.instructions-null` | `api.responses.plain`, `api.responses.instructions` |
| `api.responses.call-id` | `api.messages.call-id` |
| `api.responses.refusal` | `api.responses.history` |
| `state.n-keep.more` | `state.n-keep.part`, `state.n-keep.whole` |
| `api.messages.readme-defaults` | `api.messages.sampling-fields` |
| `actor.readme.tokens-cached` | `actor.cache-counts` |

## llama.cpp: cache reuse on a hybrid model goes on from the wrong state

**Known upstream:** [pull request 34757](https://github.com/ggml-org/llama.cpp/pull/34757), open, turns the option off for recurrent and hybrid models. The option is off by default.

With `--cache-reuse N`, or `n_cache_reuse` in a request, the server moves cached chunks to new positions when a part of the prompt before them has changed. For attention that is an approximation, since the moved entries were computed after other text. The state of a convolution cannot be moved at all. The server goes on from the state it has, which is that of the old prompt.

The smallest case is two requests of three tokens, `A B C` and then `A C D`, with `n_cache_reuse` 1. The second reply should read back `A` at place 253 and gives `B`, a token that is not in the prompt. The numpy reference tells the two causes apart: with the chunk moved and the right state it gives the right reply; with the chunk moved and the old prompt's state it gives the server's reply, all 256 tokens of it. The check is `hybrid.cache-reuse`. [`tools/hybrid_cache_reuse.py`](../tools/hybrid_cache_reuse.py) shows this and two longer cases, on b13642 and b13729.

## llama.cpp: two ways to switch adapters off do not

**Known upstream:** [issue 28674](https://github.com/ggml-org/llama.cpp/issues/28674) describes both. It was closed as stale; [pull request 28707](https://github.com/ggml-org/llama.cpp/pull/28707), which would fix them, is open.

- The server's README says that `--lora-init-without-apply` starts all adapters at scale 0. The server lists them at scale 1 and applies them (`adapter.init-without-apply`).
- It also says that an adapter which a request's `lora` list does not name counts as 0. With an empty list the request gets the global scales instead (`adapter.request-empty`). To switch adapters off for one request, name each with scale 0.

Of the group's other 35 checks, 31 pass and four report information: they send two requests with different scales at once, and llama.cpp runs those one after the other. On two older builds, b10226 and b11814, the group also shows wrong tokens after the global scale changes and after a prompt computed at another scale comes back from the prompt cache. These are [issue 30366](https://github.com/ggml-org/llama.cpp/issues/30366) and [issue 30129](https://github.com/ggml-org/llama.cpp/issues/30129), both fixed and now cases in [`retro/`](../retro); b13042 and b13642 are right.

## All 13 groups, in eight families

llama.cpp b13642, 10,000 drawn tokens per sampling law, on GitHub's Linux x64 runners, 2026-12-27 ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52147723554)):

| Family | Judged | Failed | Information |
|---|--:|--:|--:|
| Qwen3 | 635 | 40 | 12 |
| Qwen3.5 | 489 | 38 | 13 |
| Qwen3-Coder | 486 | 39 | 16 |
| GLM-4.7 | 474 | 37 | 10 |
| gpt-oss | 440 | 28 | 29 |
| Kimi K2 | 492 | 41 | 10 |
| LFM2.5 | 488 | 32 | 14 |
| Nex-N2-mini | 471 | 38 | 13 |
| all | 3,975 | 293 | 117 |

A check that reports information is neither a pass nor a failure, and is not among the judged ones. Together 3,682 of 3,975 judged checks pass, and every failure is on the list of [known ones](../known/llama.cpp-b13642.json).

**The 40 for Qwen3.** Of these, 18 have the eight causes described above: lost records (3 checks), accents (3), large integers (4), `--lora-init-without-apply` (2), an empty `lora` list (1), cache reuse on a hybrid model (1), the sliding-window checkpoint (1) and states that lack cells under `--swa-full` (3). The other 22 belong to [the findings of the search](#a-search-for-new-faults-in-llamacpp). Five more checks fail in one other family each: `api.responses.call-id` in Kimi K2, `mirror.prefill.no-thinking` and `mirror.tool-result.parts` in GLM-4.7, `mirror.tool-schema.enum-null` and `mirror.tool-schema.true` in gpt-oss.

**Why the numbers differ.** Qwen3 has more checks because the replies written by hand exist for that family only, and the group `hybrid` repeats them. Information are the tie of two experts, which the definition leaves open, checks for something llama.cpp does not do there (four send two requests with different adapter scales at once, which it runs one after the other, and three branch off from a restored slot, from which it then takes nothing), and checks that a family's format or tokenizer has no place for. The last kind is the largest for gpt-oss.

## What the new instruments found in order

- **Mixture of experts:** the chosen experts, their weights and the resulting probabilities are right in all eight families, with 1, 2, 3 and 8 experts per token. The largest difference of a log-probability is 6e-7. Drawn tokens fit in all eight as well. Where two experts tie for the last place, llama.cpp takes the lower-numbered one and transformers the higher; the definition allows both.
- **Hybrid state:** prompt cache, parallel slots, saved slots, context shift and refused drafts are right in all eight families. The one failure in each is the cache reuse above.
- **Sliding windows:** 64 of 68 judged checks pass in seven families, and 62 of 66 in gpt-oss, where two do not apply. The four failures in each are the checkpoint and the three with `--swa-full` above.
- **Other systems:** all 635 judged checks give the same verdicts on Linux x64, Linux arm64, macOS on Apple silicon and Windows x64 ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52147765918)). The output for each failure is the same too, except for two of the adapter failures on macOS: there other tokens, all equally unlikely by design, fill the end of the list of alternatives. The models under test stayed on the CPU. One helper did not: on macOS the draft model of `state.draft` was given to Metal, because llama.cpp places a draft model by an option of its own, `--spec-draft-ngl`, which the suite sets only when it is asked for layers on a card.
- **Graphics card:** on an NVIDIA RTX 5050, with Vulkan and with CUDA, no check of the whole suite changes its verdict against the CPU. The mixture-of-experts checks accept a second, calculated law there ([graphics-cards.md](graphics-cards.md)).

## llama.cpp and transformers apply top-p and temperature in opposite orders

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

## Other engines

Two sets of runs, through each engine's OpenAI-style chat API only.

**All eight families, on GitHub's runners without a graphics card**, 2026-12-27 ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52148787768)). The `engines` workflow installs each engine at a pinned version, runs the groups dice, draw, mirror and actor, and fails if a failure has no known cause. Ollama and llama-cpp-python also get the two window checks that use the chat API, and pass both in the seven families where they apply.

| Engine | Passed | Failed or could not run | Causes |
|---|--:|--:|---|
| Ollama 0.40.25 | 446 | 68 | 4 defects, 2 differences, 1 documented |
| mistral.rs 0.9.5 | 400 | 120 | 7 defects, 1 difference |
| llama-cpp-python 0.3.38 | 276 | 220 | 6 defects, 1 difference, 2 documented |
| vLLM 0.35.0, CPU build, dice and draw only | 80 | 8 | 1 defect |

[engines.md](engines.md) has every family and group, and each cause with its source and its report upstream. A *defect* contradicts a definition, which is named there; a *difference* can be defended either way. One cause often fails many checks, so the counts do not rank the engines. In short:

- **Ollama** has the three llama.cpp defects on records, integers and accents. It also leaves out an earlier turn's reasoning, which the publisher's template keeps; an open pull request adds it ([18281](https://github.com/ollama/ollama/pull/18281)). `n: 2` returns one choice, which its documentation lists as not supported.
- **mistral.rs** forces the tool calls of Qwen3, LFM2.5 and GLM-4.7 into a format that is not the one their own templates write, and streams probabilities in another shape than OpenAI's. Neither is reported as of 2026-12-27, as far as we could find. With an ordinary Qwen3-0.6B the calls stayed usable. A gpt-oss reply ends at its first token ([issue 2604](https://github.com/EricLBuehler/mistral.rs/issues/2604)).
- **llama-cpp-python** returns reasoning and tool calls as plain text, as documented; most of its failures are that. A conversation with an earlier tool call is refused, or its arguments are quoted twice ([issue 2494](https://github.com/abetlen/llama-cpp-python/issues/2494)), and a stream has no usage.
- **vLLM** draws from the right distribution in all eight families: every `draw` check passes. Its CPU backend has no attention kernel for the dice's narrow head ([issue 63507](https://github.com/vllm-project/vllm/issues/63507), open), so it ran a wider dice that computes the same function. The 8 failures are one check, `dice.reported.short-list`, in each family: a drawn token pushes a likelier one off a short list ([issue 72314](https://github.com/vllm-project/vllm/issues/72314), open), as [on a graphics card](graphics-cards.md#a-drawn-token-can-push-a-likelier-one-off-the-list).

**Qwen3 only, on an NVIDIA L4**, 2026-12-24:

| Engine | Probabilities and drawn tokens | Prompts and replies |
|---|---|---|
| vLLM 0.35.0 | no result here; [on another card](graphics-cards.md#vllms-sampling) 63 of 64 pass | 103 of 104 pass |
| SGLang 1.0.1, 16-bit weights | 10 of 10 pass | 106 of 106 pass |

**vLLM.** The one failure is known upstream ([issue 45167](https://github.com/vllm-project/vllm/issues/45167), open): when a string argument of a tool call contains the text `</tool_call>`, the call is lost. The non-streamed reply returns it as plain text; the streamed one returns a call whose arguments break off in the middle, `{"code": "print(1) #`. On the dice it did not answer. The reason was found later, on another card: an [endless loop](graphics-cards.md#vllms-sampling) in vLLM for a head as narrow as the dice's. With a wider copy its draws and probabilities are right.

**SGLang.** No failure. It does not start with 32-bit weights, because one of its kernels lacks that type ([issue 54860](https://github.com/sgl-project/sglang/issues/54860), open), so the expected probabilities were computed from the 16-bit values.

With their `qwen3` reasoning parsers, both return a reply that has no `<think>` tag as reasoning, not as content. That is a choice, and the checks ask for thinking to be off where the scripted reply has no reasoning. Both pass the checks on large integers and decomposed accents that llama.cpp fails.

**A choice in llama.cpp.** For the Qwen formats its server removes white space at the start of a plain reply; for LFM2.5 and Kimi K2 it keeps it. The checks do not judge this.

## Bugs that were already fixed

29 bugs that llama.cpp has fixed are reproduced in [`retro/`](../retro): each case fails on the last available build before the fix and passes on the first one after it. They come from a list of 60 bugs in several engines, collected before anything was built; [leads.md](leads.md) says what became of each.

## Do the checks notice faults?

A suite that passes everything would pass a correct engine too. [`tools/run_mutants.py`](../tools/run_mutants.py) puts a proxy between the suite and b13642, plants one fault at a time and looks for a check that fails with the fault and passes without it. The faults are the kind an engine could have: a sampler threshold slightly off, one wrong log-probability, a tool-call id repeated, a dropped line break, a missing `[DONE]`.

Of 135 planted faults, 134 were caught, on Qwen3 (2026-12-27, [run](https://github.com/trestoncuzzort/testnzort/actions/runs/52147723554); the table is [planted-faults.json](planted-faults.json), with the check that caught each). The missed one draws tokens at temperature 0.72 while the stated probabilities use 0.7. No probability then changes by more than 0.9 percentage points, which 10,000 draws cannot tell from chance; the same fault in the stated probabilities is caught at once.

**A healthy engine that was called wrong.** In that run and [the one before](https://github.com/trestoncuzzort/testnzort/actions/runs/52141178062), `actor.cache-counts` failed with no fault planted: "299 from the cache and 1 evaluated, not 0 and 300". The check sends six prompts to one slot and compares `cache_n`, the number of prompt tokens the server did not have to read again, with what the prompt before leaves to reuse. llama.cpp's server also keeps earlier prompts in memory (`--cache-ram`, on by default) and may put one of them into the slot first. In part 6 of 12 two faults get as far as this check on the same server, and the second time the server still had the check's own last prompt. The server was right and the check was wrong. In a normal run the check is made once, and passes. The check now starts a server without that memory, where the count follows from the slot alone, and so do the three checks of `n_keep`. The planted-fault tool no longer looks past such a failure: it stops, and prints what the check said both times. None of the 134 faults is counted as caught by this check.

The first 102 of these faults were planted before the newer groups existed. The suite of 23 December caught 55 of 102, on almost the same list, and the suite of the next day 101. Many of the present checks were written to close those gaps, so the number says how well the known gaps are closed, not how many unknown ones are left.

Most of the planted faults change requests and replies; some of these imitate a stale cache or a wrong state. Nine change the options the engine is started with instead, for example a window of 31 in place of 32. The engine's own code is never altered, so faults in its arithmetic, its cache or its kernels are covered only as far as they look like one of these. Every group takes part, without the two checks that run the 255-layer mirror.

For the newer groups there is other evidence as well:

- **moe:** with the engine forced to one expert per token, 15 of its 18 checks fail, and the three that pass are those that should.
- **window:** 22 combinations of windowed layers and window sizes give 22 different replies in the numpy reference, each the one worked out beforehand. llama.cpp, given wrong windows in the file's header, gives the five wrong replies worked out for them.
- **hybrid:** the numpy reference with the convolution state cleared is wrong at all 15 places worked out beforehand and, for Qwen3, at one more. Two older llama.cpp builds with faults in this code fail the group, but by an error or a stop, not by a wrong token.
- **adapter:** two older llama.cpp builds fail it with wrong tokens, as described above.
