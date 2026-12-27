# testnzort

**Known-answer tests for the software that runs language models.** testnzort builds seven small models by hand, with no training, so that the right output of each is known before any engine runs it. One has a fixed next-token distribution. One reads its own prompt back. One replies with a script. An inference engine that serves these files has to reproduce the answers, so each check gets a yes or a no, with no real model in the way.

These lines are from real runs against llama.cpp's server (release build b13642, CPU):

```
  PASS  dice.stated.top_p-0.895            top-p 0.895  [largest difference 1.7e-08]
  PASS  draw.top_p-0.9                     top-p 0.9: 10000 drawn tokens fit the law  [chi-square 8.7 on 6 degrees of freedom, p = 0.19]
  PASS  mirror.prompt.with-tool            the rendered prompt equals the reference, as text and as token ids
  FAIL  mirror.records.user-unicode        one probability record per generated token, each with that token's id  [254 records for 256 generated tokens]
  PASS  actor.tool-call-escapes.stream     the streamed reply, joined, is what the scripted reply means
```

**What it found.** On that build the checks fail for 31 causes, in eight model families. Six were known. The other 25 had not been reported before, as far as we could find:

- Integers above 2⁶³ − 1 in a tool definition reach the model as negative numbers. Reported as [issue 35803](https://github.com/ggml-org/llama.cpp/issues/35803).
- With sliding-window attention, going back to a saved point of the prompt cache can lose the oldest position the model should see. The instrument's reply is then wrong, and differs from what the same server answers without the cache. On a real model, Gemma 3 270M, no effect could be told from rounding. Not reported to llama.cpp as of 2026-12-27.
- [23 more](docs/findings.md#a-search-for-new-faults-in-llamacpp) come from a search with the same instruments, two of them errors in the text of llama.cpp's README. Examples: under a JSON schema the number `1e-07` comes back as `1e-0`, and a streamed reply can lose its last words at the token limit. Several are narrow. None is reported to llama.cpp as of 2026-12-27.

The six known ones are lost probability records for emoji and the like, accents that are not composed, cache reuse on hybrid models, two ways to switch LoRA adapters off that do not, and prompt states saved with `--swa-full` that lack a part; the last one can change a real model's replies. [docs/findings.md](docs/findings.md) has every cause with its check and its upstream link, and two more faults that have no check yet.

**What it claims.** Every expected value follows from how an instrument is built, or from the written definition of the chat template, the reply format or the sampler. None is recorded from an engine. The construction is written out in [docs/instruments.md](docs/instruments.md), and `testnzort selfcheck` recomputes it with a short numpy forward pass and no engine.

**What it does not claim.** A pass means the engine was right on these checks. The instruments have no realistic weights, so they cannot show a fault that needs them, such as quantization error or a GPU kernel that is wrong on large matrices. [Limits](#limits) has the full list.

## Test your llama.cpp in one line

Linux (x64, arm64) and macOS (Apple silicon):

```sh
curl -fsSL https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.sh | sh
```

Windows (x64), in PowerShell:

```powershell
irm https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.ps1 | iex
```

Nothing has to be installed first. The line fetches [uv](https://docs.astral.sh/uv/), which brings its own Python, and llama.cpp's release build b13642, both checked against SHA-256 values written in this repository. It builds the test models on your machine (509 MB), runs the checks, and says how many failed, which of those are known bugs of that build and which are new. Everything goes into one folder, `~/.cache/testnzort` (Windows: `%LOCALAPPDATA%\testnzort`); delete it to undo everything.

| Option | What runs | Time on GitHub's runners |
|---|---|---|
| none | every group of checks, 2,000 drawn tokens for each sampling law | 3 to 10 minutes |
| `--quick` | without the groups `draw`, `moedraw` and `adapter`, the two checks that run the 255-layer model, and the three longest tables: the whole vocabulary, the stop strings and the integer bounds | 2 to 6 minutes |
| `--full` | every group, 10,000 drawn tokens for each law | 6 to 16 minutes |

Each run ends by saying what it covered and what it left out. The times are for the checks alone, on GitHub's Linux (x64 and arm64), Windows and macOS runners, which have 3 or 4 processors. Those without an option are from three runs, the [newest](https://github.com/trestoncuzzort/testnzort/actions/runs/52147765918) with the present checks; those of `--quick` and `--full` are from [one run](https://github.com/trestoncuzzort/testnzort/actions/runs/52126975083), made before the last 27 checks were added. Options go after `sh -s --`: `... | sh -s -- --quick`. For Windows, the first lines of [`selftest.ps1`](selftest.ps1) show how.

To test your own build, add its path: `... | sh -s -- --llama-server /path/to/llama-server`. The models under test stay on the CPU unless the environment variable `TESTNZORT_GPU_LAYERS=999` is set. With it the self-test needs a build that can use your graphics card: it stops before the checks if the layers do not get there, and otherwise its summary names the card.

## The seven instruments

All are ordinary model files with a real model family's tokenizer and chat template, so llama.cpp treats them like a model of that family: same tokenizer code, same template, same reply parser.

| | What it computes | What it tests | Size |
|---|---|---|---|
| **dice** | One designed next-token distribution, whatever the context. The logits equal the stored values bit for bit. | Reported probabilities, every sampler setting, penalties, grammars, seeds, `n` > 1. | 1 layer, 25 MB |
| **walk** | A dice with ten laws; the last token decides which one applies. | Whether each token is drawn from the right position's logits. | 1 layer, 25 MB |
| **mirror** | Reads the whole prompt back, token by token. | What the model really received, through 255 layers of attention. | 255 layers, 102 MB |
| **actor** | The same function in 8 layers. A client decides the reply by where it writes it in its own message. | Chat template, prompt cache, parallel slots, tool-call parsing, reasoning blocks, stop strings, streaming. | 8 layers, 84 MB |
| **hybrid** | The actor's function from convolutions and attention (LFM2). | State that cannot be cut at a token: cache, slots, context shift, drafts. | 16 layers, 85 MB |
| **moe** | The last token decides which of eight experts run, with which weights (Mixtral). | Routing, expert weights, batches whose rows need different experts. | 2 layers, 84 MB |
| **window** | Reads the prompt back from 106 places back; another distance names the layer whose window is wrong (OLMo 3). | Sliding-window attention with the cache reused, shifted, saved and shared. | 3 layers, 103 MB |

Hand-made LoRA adapters and control vectors change the dice, the walk and the actor in a way that is known as well.

Eight tokenizer families are supported: Qwen3, Qwen3.5, Qwen3-Coder, GLM-4.7, gpt-oss, Kimi K2 (its template on Qwen3's vocabulary), LFM2.5 and Nex-N2-mini.

## Work with the checks

On Linux x64 with Python 3.10 or newer (on Debian and Ubuntu, `python3-venv` as well):

```sh
git clone https://github.com/trestoncuzzort/testnzort && cd testnzort
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/testnzort build        # fetches the Qwen3 tokenizer files (pinned, hash-checked), writes seven GGUF files to out/
bash tools/get-llama.sh b13642   # llama.cpp's own release build, into .cache/
.venv/bin/testnzort run --llama-server .cache/llama-b13642/llama-server --jobs 4 --known known/llama.cpp-b13642.json --receipt receipt.json
```

The run ends with `595 passed, 40 failed, 0 could not run, 12 for information`, names the 40 and exits with 0, because all of them are on the list of known failures. On GitHub's runners with 4 processors it took 8 minutes, and 3 to 14 for the other model families ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52147723554)).

`receipt.json` holds every check with the request, the expected value and what came back. `--known FILE` names the failures that are expected for a build and what each looks like, so that CI fails only on a new one, or when a listed one starts to pass. `--only dice,actor` runs some of the groups, and `testnzort selfcheck` checks the instruments without any engine. `--gpu-layers 999` puts every layer on a [graphics card](docs/graphics-cards.md), and a server that does not do so is an error. For another model family, add `--family NAME --out out-NAME` to `build` and `--models out-NAME` to `run`.

To test another engine, start it on one of the instruments and give its address. Only the checks that use the OpenAI-style chat API run this way, and for vLLM the walk as well:

```sh
.venv/bin/testnzort build --hf                                             # also writes Hugging Face folders
vllm serve out/actor-qwen3-hf --dtype float32 --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes
.venv/bin/testnzort run --url http://127.0.0.1:8000 --engine vllm --only mirror,actor
```

The dice and the walk need a wider copy for vLLM on a graphics card; [docs/graphics-cards.md](docs/graphics-cards.md#vllms-sampling) has the commands.

## What a run checks

| Group | |
|---|---|
| **dice**, **draw** | The probabilities the server states equal the law, for 36 combinations of the common sampler settings and 36 of the less common ones (typical-p, XTC, DRY, mirostat and others). For ten laws, 10,000 drawn tokens fit. The alternatives listed beside a token must be the most likely ones, in the engine's own order. |
| **walk** | Greedy steps and 10,000 drawn tokens follow the law of the token before. Seeded replies are the same alone and four at a time. |
| **mirror** | Nine chat requests (tools, Unicode, earlier reasoning, very large integers and others) reach the model exactly as the reference renders them; 27 more match in text and token count. Nearly every vocabulary entry is tokenized, and every ordinary token turned back into text. |
| **actor** | 16 scripted replies written by hand and up to 10 written by the family's own template: the parsed reply, streamed and not, means what the script says. 40 more are cut by stop strings and token limits. |
| **state** | Context shifts and which tokens they keep, a prompt saved and restored, a draft model. |
| **hybrid**, **window** | The same questions for convolution state and for sliding windows. |
| **moe**, **moedraw** | Eleven routing cases, stated and drawn, with 1, 2, 3 and 8 experts per token. |
| **adapter** | Adapters at every way of setting their scale, alone, together, in two requests sent at the same time, and with the prompt cache on. |
| **schema** | What a grammar or a JSON Schema lets through, step by step, for 19 of them and 106 pairs of integer bounds. |
| **api** | `/v1/messages`, `/v1/responses` and prefilled answers: whether the request reaches the model, and the reply says what the model wrote. |

What `schema`, `api` and the later checks of the other groups cover, and where their expected values come from, is in [docs/instruments.md](docs/instruments.md#further-checks-of-llamacpps-server).

## Results so far

| Engine | Checks | Result |
|---|---|---|
| llama.cpp b13642, CPU | all 13 groups | 595 of 635 pass, with the same verdicts on Linux x64, Linux arm64, macOS and Windows ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52147765918)) |
| | all 13 groups, eight families | 3,682 of 3,975 pass ([run](https://github.com/trestoncuzzort/testnzort/actions/runs/52147723554)); every failure is on the list of [known ones](known/llama.cpp-b13642.json) |
| llama.cpp b13642, Vulkan and CUDA, NVIDIA RTX 5050 | all groups, without the last 27 checks added | no check changes its verdict against the CPU ([details](docs/graphics-cards.md)) |
| Ollama 0.40.25, CPU | chat checks, eight families | 446 of 514 pass |
| mistral.rs 0.9.5, CPU | chat checks, eight families | 400 of 520 pass |
| llama-cpp-python 0.3.38, CPU | chat checks, eight families | 276 of 496 pass; it returns tool calls and reasoning as plain text |
| vLLM 0.35.0 | stated probabilities and drawn tokens, eight families, CPU | 80 of 88 pass; all drawn tokens fit; the failure, one check in each family, is [known](https://github.com/vllm-project/vllm/issues/72314) |
| | sampling, NVIDIA RTX 5050 | 63 of 64 pass; the failure is [known](https://github.com/vllm-project/vllm/issues/72314) |
| | prompts and replies, NVIDIA L4 | 103 of 104 pass; the failure is [known](https://github.com/vllm-project/vllm/issues/45167) |
| SGLang 1.0.1, NVIDIA L4 | chat checks | 116 of 116 pass |

Where no families are named, the result is for Qwen3. Checks that report *information* are neither passes nor failures and are not in these counts: with llama.cpp 12 for Qwen3 and 117 in all eight families, mostly because the engine never does what the check is for. One cause often fails many checks. [docs/engines.md](docs/engines.md) gives a cause for every failure of the other engines: 25 in all, 18 of them defects.

**Known bugs.** 29 bugs that llama.cpp has already fixed are written as cases that fail on the build before the fix and pass on the build after it: [`retro/`](retro). They come from 60 leads collected at the start; [docs/leads.md](docs/leads.md) says what became of each.

**Planted faults.** A proxy changes one thing at a time in what passes between the suite and a correct engine, or in the options the engine is started with: 134 of 135 such faults are noticed ([which one is not](docs/findings.md#do-the-checks-notice-faults)).

## Limits

- **No realistic weights.** Nothing here says how an engine handles a real model's numbers: quantized weights, half precision, large matrix kernels.
- **Four architectures.** Llama, and one each for convolution state, experts and sliding windows. State-space and recurrent models (Mamba, RWKV), other kinds of routing and of windows, and vision are out of reach.
- **llama.cpp gets the most checks.** The sampler, schema, state, hybrid, expert, adapter and endpoint checks need its own endpoints or its command line.
- **One graphics card.** llama.cpp and vLLM's sampling were tried on a single NVIDIA laptop card. The mixture-of-experts checks accept a second, calculated law there, because llama.cpp rounds more on a card ([why](docs/graphics-cards.md#fewer-bits-for-several-tokens-at-once)).
- **Statistics have a floor.** 10,000 draws can miss a shift of one to two percent of probability between likely tokens, and the self-test's 2,000 one of about five. The stated-probability checks are exact, but they trust what the server reports about itself.
- **Some expected replies are written by hand**, from the definition of the reply format. Where the format settles nothing, such as a closing tag inside a string, the result is reported and not judged.
- **The reference renderer is a reimplementation.** Expected chat prompts come from the family's own Jinja template rendered as Hugging Face transformers does; three prompts are pinned against transformers' output in the tests.

## Related work

llama.cpp's own tests use small real models, whose exact outputs are not known in advance. [lossless](https://github.com/audenvenn/lossless) tests whether engines sample from the distribution they report. Setting transformer weights by hand comes from interpretability research: [RASP](https://arxiv.org/abs/2106.06981) and [Tracr](https://arxiv.org/abs/2301.05062). Known-answer tests are how cryptographic libraries are validated: NIST's CAVP vectors, [Wycheproof](https://github.com/C2SP/wycheproof). [docs/design.md](docs/design.md) has more, with the decisions and where the project stands.

## Layout

- `src/testnzort/`: `instruments.py`, `hybrid.py`, `moe.py`, `window.py` and `adapters.py` build; the `ref*.py` files are the numpy forward passes; `laws.py` and `samplerlaws.py` say what each sampler must do to a known distribution, and `gbnf.py` reads grammars; `suite.py` holds the list of groups and many of the checks, `serverchecks.py` and `apichecks.py` more of them; `families/` says where each tokenizer comes from.
- `docs/`: the construction with its arithmetic, the findings, the other engines, graphics cards, the design.
- `known/`: failures expected for a build, and the causes for other engines. `retro/`: known bugs, each with its script and outcome.
- `tools/`: the runners for known bugs, planted faults and other engines, the comparison with llama.cpp's converter, and two scripts for vLLM on a graphics card.
- `research/`: the leads as they were collected before building; what became of them is in `docs/leads.md`.

## License

Apache-2.0. The tokenizer files and chat templates are fetched from their publishers' repositories at pinned revisions and are not part of this repository; `src/testnzort/families/` names the license of each.
