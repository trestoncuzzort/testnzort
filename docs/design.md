# Design

## The problem

An inference engine sits between every open model and the people who use it: llama.cpp, vLLM, SGLang, Ollama, MLX and others. When one of them computes something slightly wrong, the model still answers. A chat template rendered with one token out of place, a sampler applied in another order, a probability record dropped, a tool call whose argument lost a leading space: none of these crash, and the text that comes back still looks like an answer.

Engines are tested with real models, and for a real model nobody knows the right output in advance. So a test can only assert that the output looks plausible, or that it equals what an earlier build produced. Neither tells whether the earlier build was right.

Cryptography solved the same problem long ago with known-answer tests: inputs whose correct outputs are published, so that an implementation is right or wrong, not "close". testnzort brings that to inference engines. The missing piece was a model whose correct output is known. Such a model can be built by hand.

## Principles

1. **Known in advance.** An expected value comes from how the instrument is built, or from the written definition of the chat template, the reply format or the sampler. It is never recorded from an engine. The construction is short enough to check by reading ([instruments.md](instruments.md)) and is recomputed by a separate 60-line forward pass.
2. **Real code paths.** The instruments are ordinary model files in the Llama architecture, with a real family's tokenizer and chat template. llama.cpp picks its template handling and reply parser from those, so it treats an instrument as it treats a model of that family; vLLM and SGLang are told the parser on their command line.
3. **One layer at a time.** A check says which part failed. The scripted cases first verify the raw tokens the model emitted and only then judge the parsed reply; the sampler checks compare both what the server states and what it draws.
4. **One answer, many paths.** The same request sent streamed and not, on different endpoints, with `n` of 1 and 2, with the cache on and off, alone and beside other requests, must give the one known answer.
5. **Receipts.** Every check records the request, the expected value and what came back, in one JSON file that can be attached to a bug report.
6. **Small.** No GPU, no training, no download of model weights. Building takes seconds and a full run minutes on a laptop.
7. **Say what was not shown.** A pass is a statement about these checks. The limits are in the README, not in a footnote.

## Decisions

- **Hand-built, not trained.** The first prototype of the scripted model was trained: a 19.7M-parameter model taught in under a minute to answer five trigger words with five fixed replies. It worked through llama.cpp's server, also after quantization. It was dropped for the actor, which needs no training, can be told any reply per request, and is the same file every time it is built.
- **Plain Llama blocks.** Every engine tried so far loads them, and the path from a Hugging Face folder to GGUF for this architecture is the most travelled one.
- **GGUF written directly.** The builder needs numpy and the small `gguf` library, not PyTorch or a converter run. The output is checked to be identical to the converter's.
- **32-bit floats only.** The dice's guarantee is bit-exact logits, which a quantized file cannot give. Quantized variants would be separate instruments with their own, weaker statements.
- **Qwen3 first.** Its tokenizer files are Apache-2.0, and one template covers three parser features: ChatML turns, JSON tool calls in `<tool_call>` tags, and `<think>` reasoning blocks.
- **Text before token ids.** Where a check can be made on returned text, it is, and token ids are used when the server provides them. That keeps the suite usable on old builds, which the known-bug cases need.
- **A p-value floor of 1e-4 with fixed seeds.** A sampling law is refuted only below that, or by a single token the law makes impossible. llama.cpp repeats a seeded sample, so a build gives the same verdict every time.
- **The checks are tested too.** `tools/run_mutants.py` puts a proxy between the suite and a correct engine, plants one fault at a time and asks whether a check notices. A fault counts as caught only if the same check passes without it.
- **Known failures are described, not just named.** A list of failures expected for a build says what each looks like. A failure at the same check that looks different is reported as new.

## Where it stands

1. **Instruments and one engine.** Done: dice, walk, mirror, actor; llama.cpp's server; receipts; CI.
2. **Known bugs.** Done for now: 21 bugs that llama.cpp has fixed, each with a script that fails on the build before the fix and passes on the build after it ([`retro/`](../retro)).
3. **More reply formats.** Eight tokenizer families, with cases derived from each family's own chat template.
4. **More engines.** The chat checks run against vLLM, SGLang, Ollama and llama-cpp-python, with the Qwen3 family. Not done: vLLM's sampling, mistral.rs, and the other families on these engines.
5. **State.** A law that depends on the last token, penalties, grammar-constrained laws, a draft model, context shift, saving and restoring a slot. Not done: adapters.
6. **Other architectures.** Not started. Sliding-window, hybrid and mixture-of-experts models need instruments of their own.
7. **A self-test for users.** `testnzort run` with a receipt does the work today. A single command that fetches everything, for people who do not use Python, does not exist.

## Risks

- **Engines accept fixes, not test suites.** The realistic way for this to matter is as a source of bug reports that come with an exact reproduction, and of regression tests that need no real model.
- **Many reported wrong-output bugs need a GPU or a real model's numbers.** The instruments cannot see those.
- **Few new bugs so far.** One defect found with the instruments had not been reported before, as far as we could find ([issue 35803](https://github.com/ggml-org/llama.cpp/issues/35803)). The rest was known. So far the instruments have shown their worth as a regression kit more than as a way to find new bugs.

## Related work

- llama.cpp's server tests use small real models, since November 2026 including [small-test](https://github.com/ggml-org/llama.cpp/pull/28815), a pruned 95M-parameter model made for that purpose.
- [lossless](https://github.com/audenvenn/lossless) tests, with real models, whether an engine samples from the distribution it reports.
- [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) measures tool calling end to end with the user's own model.
- vLLM has an open request for a conformance suite for one part of its engine, KV-cache key partitioning ([issue 53194](https://github.com/vllm-project/vllm/issues/53194)).
- Hand-set and compiled transformer weights: [RASP](https://arxiv.org/abs/2106.06981), [Tracr](https://arxiv.org/abs/2301.05062). Rotary position embeddings, which the registers use as a pointer: [RoFormer](https://arxiv.org/abs/2104.09864).
- Known-answer testing elsewhere: NIST's Cryptographic Algorithm Validation Program, [Wycheproof](https://github.com/C2SP/wycheproof), and test262 for JavaScript engines.
