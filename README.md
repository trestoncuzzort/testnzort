# testnzort

**Known-answer tests for the software that runs language models.** testnzort builds four small models by hand, with no training, so that the right output of each is known before any engine runs it. One has a fixed next-token distribution. One has a distribution that depends on the last token. One reads its own prompt back. One replies with a script. An inference engine that serves these files has to reproduce the answers, so each check gets a yes or a no, with no real model in the way.

These lines are from a real run against llama.cpp's server (release build b13642, CPU):

```
  PASS  dice.stated.top_p-0.895            top-p 0.895  [largest difference 1.7e-08]
  PASS  draw.top_p-0.9                     top-p 0.9: 10000 drawn tokens fit the law  [chi-square 8.7 on 6 degrees of freedom, p = 0.19]
  PASS  mirror.prompt.with-tool            the rendered prompt equals the reference, as text and as token ids
  FAIL  mirror.records.user-unicode        one probability record per generated token, each with that token's id  [254 records for 256 generated tokens]
  PASS  actor.tool-call-escapes.stream     the streamed reply, joined, is what the scripted reply means

198 passed, 10 failed, 0 could not run, 0 for information; 145.3 s
```

The ten failures have three causes, all in that build:

- Probability records are lost for characters that are spread over several tokens, such as emoji. Already reported ([issue 31451](https://github.com/ggml-org/llama.cpp/issues/31451)).
- Accented letters that arrive as letter plus accent are not composed, although the tokenizer asks for it. Known ([pull request 30708](https://github.com/ggml-org/llama.cpp/pull/30708)).
- Integers above 2⁶³ − 1 in a tool definition reach the model as negative numbers. Found with testnzort and reported ([issue 35803](https://github.com/ggml-org/llama.cpp/issues/35803)).

[docs/findings.md](docs/findings.md) has the details.

**What it claims.** Every expected value follows from how an instrument is built, or from the written definition of the chat template, the reply format or the sampler. None is recorded from an engine. The construction is written out in [docs/instruments.md](docs/instruments.md), and `testnzort selfcheck` recomputes it with a 60-line numpy forward pass and no engine. Sampling laws are checked against the probabilities the server states (to 2e-6) and against 10,000 tokens it really draws.

**What it does not claim.** A pass means the engine was right on these checks. The instruments have no realistic weights, so they cannot show a fault that needs them: quantization error, a GPU kernel that is wrong on large matrices, an architecture other than plain Llama. [Limits](#limits) has the full list.

## The four instruments

All are ordinary model files in the Llama architecture. They carry a real model family's tokenizer and chat template, so llama.cpp treats them like a model of that family: same tokenizer code, same template, same reply parser.

| | What it computes | What it tests | Size |
|---|---|---|---|
| **dice** | The next-token distribution is one designed constant, whatever the context: ten digit tokens with probabilities 0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01. The logits equal the stored values bit for bit. | Reported probabilities, every sampler setting, penalties, the order samplers run in, grammars, seeds, `n` > 1, streaming. | 1 layer, 25 MB |
| **walk** | A dice with ten laws; the last token decides which one applies. | Whether each token is drawn from the right position's logits: long replies, parallel replies, draft models. | 1 layer, 25 MB |
| **mirror** | After `L` layers it names the token that stood `L` places earlier, or the first token if there are not that many. Generating after a prompt therefore reads the whole prompt back. | What the model really received, through 255 layers of attention. | 255 layers, 102 MB |
| **actor** | The same function from layers that look 1, 2, 4, ... places back, so 8 layers do the work of 255. A client decides the reply by where it writes it in its own message. | Chat template, tokenization, special tokens, prompt cache, parallel slots, token counts, tool-call parsing, reasoning blocks, stop strings, streaming. | 8 layers, 84 MB |

No weight is trained. Building all four takes a few seconds.

Eight tokenizer families are supported: Qwen3, Qwen3.5, Qwen3-Coder, GLM-4.7, gpt-oss, Kimi K2 (its template on Qwen3's vocabulary), LFM2.5 and Nex-N2-mini. Between them they reach several of llama.cpp's reply parsers.

## Try it

On Linux x64 with Python 3.10 or newer (on Debian and Ubuntu, `python3-venv` as well):

```sh
git clone https://github.com/trestoncuzzort/testnzort && cd testnzort
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/testnzort build        # fetches the Qwen3 tokenizer files (pinned, hash-checked), writes four GGUF files to out/
bash tools/get-llama.sh b13642   # llama.cpp's own release build, into .cache/
.venv/bin/testnzort run --llama-server .cache/llama-b13642/llama-server --jobs 4 --known known/llama.cpp-b13642.json --receipt receipt.json
```

The run takes six to seven minutes on a 10-core laptop and two and a half on a 16-thread server with `--jobs 8`; most of it is drawing tokens and the 255-layer mirror. `--only dice,actor` takes about a minute. `testnzort selfcheck` checks the instruments without any engine in about a minute and a half.

`receipt.json` holds every check with the request, the expected value and what came back. `--known FILE` names the failures that are expected for a build and what each looks like, so that CI fails only on a new one, or when a listed one starts to pass. For another model family, add `--family NAME --out out-NAME` to `build` and `--models out-NAME` to `run`.

To test another engine, start it on one of the instruments and give its address:

```sh
.venv/bin/testnzort build --hf                                             # also writes Hugging Face folders
vllm serve out/actor-qwen3-hf --dtype float32 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes
.venv/bin/testnzort run --url http://127.0.0.1:8000 --engine vllm --only mirror,actor
```

Only the checks that use the OpenAI-style chat API run this way.

## What a run checks

**dice.** The probabilities the server reports equal the designed ones, on `/completion`, chat and streamed chat, at every position. For 36 requests with different sampler settings the probabilities it states after its samplers equal the law: temperatures, top-k, top-p and min-p on both sides of a boundary, logit bias, repeat, presence and frequency penalties, and combinations.

**draw.** For ten laws, 10,000 drawn tokens fit. Neighbouring draws are independent. A grammar cuts the law without bending it. The same seed repeats a sample and another changes it. Top-p and temperature are applied in the documented order.

**walk.** Twelve greedy steps show the right token and the right law at each. Ten thousand drawn tokens follow the law of the token before. Seeded replies are the same alone and four at a time.

**mirror.** Nine chat requests (system prompt, Unicode, several turns, white space, decomposed accents, tools, an earlier tool call, earlier reasoning, very large integers) reach the model exactly as the reference renders them, as text and as token ids. The token counts are right, and there is one probability record per token. Forty-eight requests over four slots with the prompt cache on each read back their own prompt.

**actor.** Scripted replies: 16 written by hand from the Qwen3 format, and 10 that each family's own chat template writes (8 or 9 for families whose template refuses some). For each: the model wrote exactly the script, the parsed reply means what the script says, the streamed reply means the same, and `usage` and `finish_reason` are right.

**state.** The reply survives context shifts. A prompt saved to disk and restored continues correctly. A draft model changes nothing but the speed.

## Results so far

| Engine | Checks | Result |
|---|---|---|
| llama.cpp b13642, server, CPU | all 208 | 198 pass; 10 fail for the three reasons above |
| vLLM 0.35.0, NVIDIA L4 | prompts and replies | 103 of 104 pass; the failure is [known](https://github.com/vllm-project/vllm/issues/45167). Its sampling is unchecked |
| SGLang 1.0.1, NVIDIA L4 | all chat checks | 116 of 116 pass |
| Ollama 0.40.25, CPU | all chat checks | 101 of 112 pass |
| llama-cpp-python 0.3.38, CPU | sampling and replies | sampling: 9 of 10 pass. Without options for it, it returns tool calls and reasoning as plain text |

These are results for the Qwen3 family; [docs/findings.md](docs/findings.md#5-other-engines) explains each failure. On llama.cpp the other seven families were run as well. Their failures have the same three causes and no others; gpt-oss has none.

**Known bugs.** 21 bugs that llama.cpp has already fixed are written as cases that fail on the build before the fix and pass on the build after it: [`retro/`](retro).

**Planted faults.** A proxy that changes one thing at a time in what passes between the suite and a correct engine: 101 of 102 such faults are noticed. The one that is not, tokens drawn at temperature 0.72 instead of 0.7, is too small for 10,000 draws to show ([findings](docs/findings.md#7-do-the-checks-notice-faults)).

## Limits

- **No realistic weights.** The instruments exercise the forward pass, the tokenizer, the template, the samplers, the cache and the parsers. They say nothing about how an engine handles a real model's numbers: quantized weights, half precision, large matrix kernels.
- **One architecture.** Plain Llama blocks with rotary positions. Bugs that live in sliding-window attention, mixture-of-experts layers, recurrent or hybrid state, or vision towers are out of reach.
- **llama.cpp gets the most checks.** The sampler, state and token-id checks need its own endpoints. Other engines get the chat checks only, and were tried with the Qwen3 family only. llama.cpp itself was run on CPUs only.
- **Statistics have a floor.** 10,000 draws can miss a shift of one to two percent of probability between likely tokens. The stated-probability checks are exact, but they trust what the server reports about itself.
- **Some expected replies are written by hand**, from the definition of the reply format. One line break next to a block may be left in or taken out. Where the format settles nothing, such as a closing tag inside a string, the result is reported and not judged.
- **The actor needs room.** A scripted reply and what the template adds after the message must fit in 256 tokens.
- **The reference renderer is a reimplementation.** Expected chat prompts come from the family's own Jinja template rendered as Hugging Face transformers does; three prompts are pinned against transformers' output in the tests.

## Related work

- llama.cpp's own tests use small real models; since November 2026 they include [small-test](https://github.com/ggml-org/llama.cpp/pull/28815), a pruned 95M-parameter model for server tests. A trained model gives realistic text, and its exact outputs are not known in advance.
- [lossless](https://github.com/audenvenn/lossless) tests whether engines sample from the distribution they report, with a statistical test on real models.
- [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) checks tool calling end to end with the user's own model.
- Hand-set transformer weights have a history in interpretability research: [RASP](https://arxiv.org/abs/2106.06981) and [Tracr](https://arxiv.org/abs/2301.05062) compile programs into weights. testnzort uses the idea for testing engines.
- Known-answer tests are how cryptographic libraries are validated: NIST's CAVP vectors, [Wycheproof](https://github.com/C2SP/wycheproof). testnzort tries to bring that practice to inference engines.

## Layout

- `src/testnzort/instruments.py`: the builders. `refmodel.py`: the numpy forward pass. `laws.py`: what each sampler must do to a known distribution. `stats.py`: the tests on drawn tokens.
- `src/testnzort/suite.py`: the checks. `cases.py`: the scripted replies. `actor.py`: how a script is placed in a prompt. `families/`: where each family's tokenizer files come from.
- `retro/`: known bugs, each with its script and outcome. `known/`: failures expected for a build.
- `tools/`: the runner for known bugs, the fault-injecting proxy, the comparison with llama.cpp's converter.
- `docs/`: the construction with its arithmetic, the design and where it stands, the findings.
- `research/`: leads collected before building; not verified, except those that became cases in `retro/`.

## License

Apache-2.0. The tokenizer files and chat templates are fetched from their publishers' repositories at pinned revisions and are not part of this repository; `src/testnzort/families/` names the license of each.
