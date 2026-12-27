# Known-bug cases

Each folder here is one bug that an inference engine has already fixed, written as a known-answer case. A case **holds** when it fails on the last release build before the fix and passes on the first one that contains it. That is the evidence that an instrument catches the kind of bug real users hit.

All of them are bugs of llama.cpp that show in its server.

| Case | Model family | Bug | Fails on | Passes on |
|---|---|---|---|---|
| [allof-plain-types](allof-plain-types) | qwen3 | A JSON schema `allOf` made of plain types compiled to a grammar that only allows `{}` ([issue](https://github.com/ggml-org/llama.cpp/issues/31805), [fix](https://github.com/ggml-org/llama.cpp/pull/31834)) | b12253 | b12254 |
| [bare-think-prefill](bare-think-prefill) | nex-n2-mini | The reasoning arrived in content when the template ends its generation prompt with a bare `<think>` ([fix](https://github.com/ggml-org/llama.cpp/pull/24674)) | b9985 | b9986 |
| [checkpoint-of-unrelated-prompt](checkpoint-of-unrelated-prompt) | qwen3 | Sliding window: a checkpoint of an earlier, unrelated prompt was restored into a new prompt ([fix](https://github.com/ggml-org/llama.cpp/pull/30666)) | b11734 | b11738 |
| [combining-marks-split](combining-marks-split) | gpt-oss | The GPT-4o pre-tokenizer split combining marks off their letters ([issue](https://github.com/ggml-org/llama.cpp/issues/30787), [fix](https://github.com/ggml-org/llama.cpp/pull/30845)) | b11752 | b11753 |
| [detokenize-space-before-punctuation](detokenize-space-before-punctuation) | lfm2.5 | Detokenizing deleted the space before punctuation for LFM2 and other vocabularies ([issue](https://github.com/ggml-org/llama.cpp/issues/30905), [fix](https://github.com/ggml-org/llama.cpp/pull/30940)) | b11813 | b11814 |
| [draft-token-logprobs](draft-token-logprobs) | qwen3 | With a draft model, every token after the first was reported with log-probability 0.0 and no alternatives ([issue](https://github.com/ggml-org/llama.cpp/issues/27972), [fix](https://github.com/ggml-org/llama.cpp/pull/27196)) | b11774 | b11776 |
| [gemma4-byte-tokens-vanish](gemma4-byte-tokens-vanish) | made by hand | Gemma 4 vocabularies: characters written as byte tokens vanished from the text ([issue](https://github.com/ggml-org/llama.cpp/issues/21423), [fix](https://github.com/ggml-org/llama.cpp/pull/21488)) | b8676 | b8678 |
| [grammar-file-ignored](grammar-file-ignored) | qwen3 | `llama-server` ignored the grammar given with `--grammar-file` ([issue](https://github.com/ggml-org/llama.cpp/issues/21262), [fix](https://github.com/ggml-org/llama.cpp/pull/21543)) | b8724 | b8726 |
| [kimi-k2-response-format](kimi-k2-response-format) | kimi-k2 | `response_format: json_schema` was silently ignored for models with the Kimi K2 chat template ([issue](https://github.com/ggml-org/llama.cpp/issues/35187), [fix](https://github.com/ggml-org/llama.cpp/pull/35194)) | b13623 | b13627 |
| [lfm2-response-format](lfm2-response-format) | lfm2.5 | LFM2.5 chat handler ignored `response_format: json_schema` ([fix](https://github.com/ggml-org/llama.cpp/pull/24377)) | b9589 | b9590 |
| [lfm2-string-escapes](lfm2-string-escapes) | lfm2.5 | LFM2.5 tool calls: escapes in string arguments came back escaped twice ([fix](https://github.com/ggml-org/llama.cpp/pull/24667)) | b9659 | b9660 |
| [lora-global-scale-cached-slot](lora-global-scale-cached-slot) | qwen3 | After the global LoRA scale changed, a slot went on from the state computed under the old scale ([issue](https://github.com/ggml-org/llama.cpp/issues/30366), [fix](https://github.com/ggml-org/llama.cpp/pull/30367)) | b12409 | b12410 |
| [lora-scale-ram-prompt-cache](lora-scale-ram-prompt-cache) | qwen3 | The RAM prompt cache gave a request the state another LoRA scale had computed ([issue](https://github.com/ggml-org/llama.cpp/issues/30129), [fix](https://github.com/ggml-org/llama.cpp/pull/32434)) | b12497 | b12498 |
| [n-choices-same-seed](n-choices-same-seed) | qwen3 | `n` > 1 with a fixed seed returned the same sample for every choice ([fix](https://github.com/ggml-org/llama.cpp/pull/18700)) | b7681 | b7682 |
| [qwen3-coder-empty-string-argument](qwen3-coder-empty-string-argument) | qwen3-coder | Qwen3-Coder format: an empty string argument swallowed the argument after it ([issue](https://github.com/ggml-org/llama.cpp/issues/33752), [fix](https://github.com/ggml-org/llama.cpp/pull/33772)) | b13043 | b13044 |
| [qwen3-coder-leading-space-argument](qwen3-coder-leading-space-argument) | qwen3-coder | Tagged tool calls: one leading space was cut from string arguments ([issue](https://github.com/ggml-org/llama.cpp/issues/23535), [fix](https://github.com/ggml-org/llama.cpp/pull/24624)) | b9642 | b9644 |
| [qwen3-coder-properties-with-oneof](qwen3-coder-properties-with-oneof) | qwen3-coder | A tool schema with properties and a root `oneOf` could only be called with no arguments ([issue](https://github.com/ggml-org/llama.cpp/issues/33897), [fix](https://github.com/ggml-org/llama.cpp/pull/33927)) | b13042 | b13043 |
| [reasoning-budget-forced-tokens](reasoning-budget-forced-tokens) | qwen3 | At the reasoning budget the server emitted junk instead of its message and the closing think tag ([issue](https://github.com/ggml-org/llama.cpp/issues/22717), [fix](https://github.com/ggml-org/llama.cpp/pull/22740)) | b9077 | b9079 |
| [repeat-penalty-uncached-prompt](repeat-penalty-uncached-prompt) | qwen3 | Repetition penalty ignored the prompt tokens that were not already cached ([issue](https://github.com/ggml-org/llama.cpp/issues/8971), [fix](https://github.com/ggml-org/llama.cpp/pull/10019)) | b3967 | b3970 |
| [response-format-top-level-schema](response-format-top-level-schema) | qwen3 | `response_format: json_schema` with the schema at the top level was silently unconstrained ([issue](https://github.com/ggml-org/llama.cpp/issues/10732), [fix](https://github.com/ggml-org/llama.cpp/pull/28697)) | b12228 | b12229 |
| [slot-restore-loses-checkpoints](slot-restore-loses-checkpoints) | qwen3 | Sliding window: after a slot was saved and restored, the next prompt was processed from its first token again ([fix](https://github.com/ggml-org/llama.cpp/pull/26004)) | b11505 | b11507 |
| [spm-prepend-scheme-first](spm-prepend-scheme-first) | made by hand | SentencePiece vocabularies: a space was put after every special token although the file asks for one at the start only ([fix](https://github.com/ggml-org/llama.cpp/pull/31986)) | b12738 | b12751 |
| [stale-window-checkpoint](stale-window-checkpoint) | qwen3 | Sliding window: a checkpoint reaching past the point where the prompt changed was kept and restored later ([issue](https://github.com/ggml-org/llama.cpp/issues/20532), [fix](https://github.com/ggml-org/llama.cpp/pull/20671)) | b8392 | b8393 |
| [stream-drops-think-tag](stream-drops-think-tag) | qwen35 | `reasoning_format: none`: the streamed reply lost the opening `<think>` that the non-streamed reply had ([issue](https://github.com/ggml-org/llama.cpp/issues/23320), [fix](https://github.com/ggml-org/llama.cpp/pull/24281)) | b9566 | b9567 |
| [stream-finish-index](stream-finish-index) | qwen3 | The final chunk of a streamed reply always said index 0 when `n` > 1 ([fix](https://github.com/ggml-org/llama.cpp/pull/20226)) | b8234 | b8235 |
| [tool-call-in-open-think](tool-call-in-open-think) | qwen35 | Qwen3.5: a tool call written before `</think>` was returned as reasoning text, not as a call ([issue](https://github.com/ggml-org/llama.cpp/issues/20837), [fix](https://github.com/ggml-org/llama.cpp/pull/26252)) | b10226 | b10227 |
| [tool-call-no-arguments](tool-call-no-arguments) | glm47 | A GLM-4.7 tool call without arguments failed to parse and returned HTTP 500 ([issue](https://github.com/ggml-org/llama.cpp/issues/20650), [fix](https://github.com/ggml-org/llama.cpp/pull/20764)) | b8429 | b8457 |
| [untyped-enum-string-argument](untyped-enum-string-argument) | qwen3-coder | Tagged tool calls: a string argument with a nullable schema, or an enum without a type, came back as broken JSON ([issue](https://github.com/ggml-org/llama.cpp/issues/21316), [fix](https://github.com/ggml-org/llama.cpp/pull/21327)) | b8653 | b8656 |
| [usage-n-choices](usage-n-choices) | qwen3 | `usage.completion_tokens` counted only one choice when `n` > 1 ([issue](https://github.com/ggml-org/llama.cpp/issues/29451), [fix](https://github.com/ggml-org/llama.cpp/pull/29486)) | b11781 | b11782 |

All 29 hold, on a 16-thread Linux x64 machine. The first 21 were last run together on 2026-12-24; the eight newer ones (`checkpoint-of-unrelated-prompt`, `gemma4-byte-tokens-vanish`, the two `lora-` cases, `slot-restore-loses-checkpoints`, `spm-prepend-scheme-first`, `stale-window-checkpoint` and `untyped-enum-string-argument`) were run on 2026-12-27.

Run one with `.venv/bin/python tools/retro.py retro/SLUG`, or all with `.venv/bin/python tools/retro.py retro/* --jobs 4`. The runner downloads both builds (llama.cpp's own Linux x64 CPU release binaries), builds the instruments for the case's family if `out/` (or `out-FAMILY/`) has none yet, runs the case on each build and writes `result.json`.

## Writing a case

A case is a folder `retro/SLUG/` with:

- `case.json`: `title`, `engine`, `issue` (URL of the report), `fix` (URL of the fixing pull request), `fix_commit`, `before` and `after` (release tags), `instrument`, and `family` when it is not `qwen3`.
- `case.py`: a function `check(lab)` that returns `{"ok": bool, "expected": ..., "observed": ...}`. `lab` is a [`testnzort.lab.Lab`](../src/testnzort/lab.py): the tokenizer family, the built instruments, and `lab.server(kind, args=...)` to start the engine on one of them.
- `result.json`: written by the runner.
- `notes.md`: only if something needs saying, in particular when the case does not hold.

What several cases share is a module beside the folders: `lora_swap.py` (a hand-made LoRA adapter) and `window4.py` (the sliding-window model).

`.venv/bin/python tools/builds_around.py FIX_COMMIT` prints the release tags on either side of a commit.

What makes a case good:

1. **The expected value is known without the engine.** It follows from how the instrument is built (see [docs/instruments.md](../docs/instruments.md)) or from the definition of the reply format, the JSON schema or the grammar in the request. It is never "whatever the fixed build returns".
2. **`ok` is true only when the behaviour is right, and false only when it is wrong.** If the server does not start, a control goes wrong or a request fails in a way the bug report does not describe, `check` raises, and the runner reports "could not run". That never counts as failing before the fix. When an HTTP error is the bug itself, `check` catches it and says so.
3. **It is the reported bug.** The request reproduces what the report describes. If the case fails before the fix for some other reason, such as an endpoint that did not exist yet, it does not count.
4. **It is small.** One request where one will do, a few seconds per build.

A case that cannot be made to hold is still worth its folder: `notes.md` then says what was tried and what each build returned.

## Another tokenizer family

A bug in the handling of another model family's reply format needs that family's tokenizer and chat template, because the engine picks its parser from the template. Eight families are there now: `qwen3`, `qwen35`, `qwen3-coder`, `glm47`, `gpt-oss`, `kimi-k2`, `lfm2.5` and `nex-n2-mini`. To add one:

1. Write `src/testnzort/families/NAME.json` (the fields are described at the top of [`tok.py`](../src/testnzort/tok.py)): the URL prefix of the publisher's repository at a pinned revision, the sha256 of each tokenizer file, the licence, and `gguf_pre`, the name llama.cpp gives the pre-tokenizer (the converter's log prints it, and `convert_hf_to_gguf_update.py` lists them). To pair an existing vocabulary with another template, name the template's URL and sha256 in `chat_template`; it is downloaded, not copied into this repository.
2. `testnzort build --family NAME --out out-NAME --hf`, then `testnzort selfcheck --family NAME --quick`.
3. Check the files against llama.cpp's converter, as described in [docs/instruments.md](../docs/instruments.md#the-model-files).
4. Set `"family": "NAME"` in `case.json`.

Only byte-level BPE vocabularies (GGUF tokenizer model `gpt2`) are supported today. SentencePiece vocabularies, such as Gemma's, are not. Two cases get round this with a vocabulary of a few hundred tokens that `case.py` writes by hand, of the types `llama` (`spm-prepend-scheme-first`) and `gemma4` (`gemma4-byte-tokens-vanish`). That is enough for a fault of the tokenizer itself, not for a chat template or a reply format. The `kimi-k2` family pairs the Kimi K2 chat template with the Qwen3 vocabulary, because Kimi's own is published only in another format.
