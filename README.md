# testnzort

**Known-answer tests for the software that runs language models.** testnzort builds three small models by hand, with no training, so that the right output of each is known before any engine runs it. One has a fixed next-token distribution. One reads its own prompt back. One replies with a script. An inference engine that serves these files has to reproduce the answers exactly, so "is this engine computing correctly?" gets a yes or a no on a laptop, with no real model in the way.

These lines are from a real run against llama.cpp's server (release build b13642, on a laptop CPU):

```
  PASS  dice.law.top_p-0.9.stated          top-p 0.9: probabilities the server states after its samplers  [largest difference 1.73e-08]
  PASS  dice.law.top_p-0.9.drawn           top-p 0.9: 10000 tokens actually drawn  [chi-square 1.5 on 6 degrees of freedom, p = 0.959, impossible tokens drawn: 0]
  PASS  mirror.chat.with-tool              the chat prompt the model received equals the reference rendering  [compared as text and as token ids]
  FAIL  mirror.records.user-unicode        one probability record per generated token, each with that token's id  [records are missing or carry other ids]
  PASS  actor.tool-call-escapes.stream     the streamed reply, joined, is what the scripted reply means

98 passed, 1 failed, 0 could not run, 0 for information; 351.8 s
```

The one failure is a real defect of that build: when a character such as an emoji is spread over several tokens, the server returns 254 probability records for 256 generated tokens. It was already reported upstream ([llama.cpp issue 31451](https://github.com/ggml-org/llama.cpp/issues/31451), open). testnzort did not know about it; the mirror model ran into it on its first full run. See [docs/findings.md](docs/findings.md).

**What it claims.** Every expected value follows from how an instrument is built, and the construction is written out in [docs/instruments.md](docs/instruments.md). `testnzort selfcheck` recomputes each instrument's function with a 60-line numpy forward pass and no engine. The model files hold the same tensors, bit for bit, and the same header fields as the files llama.cpp's own converter writes from the same weights ([tools/compare_with_converter.py](tools/compare_with_converter.py)). A sampling law is checked twice: against the probabilities the server states (to 2e-6), and against 10,000 tokens it actually draws (chi-square, fixed seeds, so a result repeats).

**What it does not claim.** A pass means the engine was right on these checks. The instruments have no realistic weights, so they cannot show a fault that needs them: quantization error, a GPU kernel that is wrong on large matrices, an architecture other than plain Llama. No new engine bug has been found with it yet; the one defect it caught was already known. Today it drives one engine (llama.cpp's server, on CPU) with one tokenizer family (Qwen3). [Limits](#limits) has the full list.

**Status: milestone 1 of 7.** The three instruments, the llama.cpp driver, 99 checks, receipts and CI are done. Milestone 2 is next: for bugs that engines have already fixed, show that an instrument fails on the build before the fix and passes after it. [docs/design.md](docs/design.md) has the plan and the reasons.

## The three instruments

All three are ordinary model files in the Llama architecture. They carry a real model family's tokenizer and chat template (Qwen3 today), so an engine treats them like a model of that family: same tokenizer code, same template, same reply parser.

| | What it computes | What it tests | Size |
|---|---|---|---|
| **dice** | The next-token distribution is one designed constant, whatever the context: ten digit tokens with probabilities 0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01. The logits equal the stored values bit for bit. | Reported probabilities, every sampler setting, the order samplers run in, seeds, `n` > 1, streaming. | 1 layer, 25 MB |
| **mirror** | After `L` layers it names the token that stood `L` places earlier, or the first token if there are not that many. Generating after a prompt therefore reads the whole prompt back, first token first. | What the model really received: chat template rendering, tokenization, special tokens, prompt caching, parallel slots, token counts. | 255 layers, 102 MB |
| **actor** | The same register with layers that look 1, 2, 4, ... places back, so 8 layers reach 255 places. It repeats whatever the prompt holds 256 tokens back. A client decides the reply by where it writes it in its own message. | What the engine makes of a reply: tool-call parsing, reasoning blocks, stop strings, token limits, streamed against non-streamed. | 8 layers, 84 MB |

No weight is trained. Each is set by a few lines of numpy, and building all three takes about two seconds.

## Try it

On Linux x64 with Python 3.10 or newer:

```sh
git clone https://github.com/trestoncuzzort/testnzort && cd testnzort
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/testnzort build        # fetches the Qwen3 tokenizer files (pinned, hash-checked), writes three GGUF files to out/
.venv/bin/testnzort selfcheck    # the instruments against their designed functions, no engine
bash tools/get-llama.sh b13642   # llama.cpp's own release build, into .cache/
.venv/bin/testnzort run --llama-server .cache/llama-b13642/llama-server --receipt receipt.json
```

The run takes about six minutes on a 16-core laptop; most of that is the 255-layer mirror. `--only dice,actor` finishes in about two. `receipt.json` holds every check with the request sent, the expected value and what came back.

To test another build, point `--llama-server` at its binary. `--known FILE` names failures that are expected for a build, so that CI fails only on a new one, or when a listed one starts to pass; [known/llama.cpp-b13642.json](known/llama.cpp-b13642.json) is the list for b13642.

## What a run checks

**With the dice.** The probabilities the server reports for the next token equal the designed ones, on the native and the chat endpoint. Then, for each sampler setting (none, temperature 0.7 and 2, top-k 3, top-p 0.9, min-p 0.25, a chain of three, a logit bias): the probabilities the server states after its sampler chain equal the law, and 10,000 drawn tokens fit it. Top-p and temperature are applied in the documented order. The same seed repeats a sample and another seed changes it. Temperature 0 picks the most likely token every time. A streamed sample equals the non-streamed one. `n = 2` gives two different samples numbered 0 and 1.

**With the mirror.** Prompts given as token lists come back exactly, for lengths from 1 to more than the register holds. For four chat requests (system and user, Unicode, three turns, a tool definition) the prompt the model received equals the reference rendering of the family's template, token for token; `usage.prompt_tokens` equals the number of tokens read back; and there is one probability record per generated token. Forty-eight requests over four parallel slots, with the prompt cache on and shared prefixes, each read back their own prompt.

**With the actor.** Fifteen scripted replies: plain text, Unicode, a code block, JSON that must stay text when no tool is declared, tool calls (one, two, with arguments that have leading spaces, escapes, an empty string, a closing tag inside a string), text before a tool call, a reasoning block before text and before a tool call, a stop string, a token limit. For each: the model emitted exactly the scripted tokens, the parsed reply means what the script says, the streamed reply joined together means the same, and the two are equal.

## What it has found

One defect, already known: [llama.cpp issue 31451](https://github.com/ggml-org/llama.cpp/issues/31451), dropped probability records for characters that span several tokens. The mirror reproduces it in seconds with no real model.

One difference in meaning between two engines, which is documented behaviour on both sides and not a bug: for the same request, `temperature: 2, top_p: 0.9`, llama.cpp cuts by top-p first and then applies the temperature, and Hugging Face transformers does it the other way round. With the dice, 7 tokens can come out of llama.cpp and 8 out of transformers.

| Same dice, same request | top-p first, then temperature | temperature first, then top-p |
|---|---|---|
| llama.cpp server b13642 | fits (p = 0.93) | refuted (p = 8e-149) |
| transformers 5.27.1 `generate` | refuted (699 impossible tokens in 10,000) | fits (p = 0.60) |

Numbers and how to reproduce them: [docs/findings.md](docs/findings.md).

## Limits

- **One engine, one family, CPU.** Only llama.cpp's server is driven, with the Qwen3 tokenizer and template, and it was run on Linux x64 CPUs only. Other engines and reply formats are milestones 3 and 4.
- **No realistic weights.** The instruments exercise the forward pass, the tokenizer, the template, the samplers, the cache and the parsers. They say nothing about how an engine handles a real model's numbers: quantized weights, half precision on a GPU, large matrix kernels.
- **One architecture.** Plain Llama blocks with rotary positions. Bugs that live in sliding-window attention, recurrent or hybrid state, or vision towers are out of reach until instruments exist in those architectures.
- **Statistics have a floor.** 10,000 draws cannot see a deviation much below one percent of probability mass. The stated-probability checks are exact, but they trust what the server reports about itself.
- **Expected replies are written by hand.** For the scripted cases the expected parse comes from the reply format's definition. Where the format leaves something open, such as blank lines around a block, the comparison ignores it.
- **The actor needs room.** A scripted reply and what the template adds after the message must fit in 256 tokens.
- **The reference renderer is a reimplementation.** Expected chat prompts come from the family's own Jinja template rendered as Hugging Face transformers does; three prompts are pinned against transformers' output in the tests.

## Related work

- llama.cpp's own tests use small real models; since November 2026 they include [small-test](https://github.com/ggml-org/llama.cpp/pull/28815), a pruned 95M-parameter model for server tests. A trained model gives realistic text, and its exact outputs are not known in advance.
- [lossless](https://github.com/audenvenn/lossless) tests whether engines sample from the distribution they report, with a statistical test on real models.
- [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) checks tool calling end to end with the user's own model.
- Hand-set transformer weights have a history in interpretability research: [RASP](https://arxiv.org/abs/2106.06981) and [Tracr](https://arxiv.org/abs/2301.05062) compile programs into weights. testnzort uses the idea for testing engines.
- Known-answer tests are how cryptographic libraries are validated: NIST's CAVP vectors, [Wycheproof](https://github.com/C2SP/wycheproof). testnzort tries to bring that practice to inference engines.

## Layout

- `src/testnzort/instruments.py`: the three builders. `refmodel.py`: the numpy forward pass. `laws.py`: what each sampler must do to a known distribution.
- `src/testnzort/suite.py`: the checks. `cases.py`: the scripted replies. `actor.py`: how a script is placed in a prompt.
- `docs/`: the construction with its arithmetic, the design and plan, the findings.
- `research/`: leads collected before building (known engine bugs to reproduce); not yet verified.

## License

Apache-2.0. The tokenizer files are fetched from the Qwen3 model repository (Apache-2.0) at a pinned revision and are not part of this repository.
