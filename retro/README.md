# Known-bug cases

Each folder here is one bug that an inference engine has already fixed, written as a known-answer case. A case **holds** when it fails on the release build just before the fix and passes on the first build that contains it. That is the evidence that an instrument catches the kind of bug real users hit.

| Case | Engine | Bug | Fails on | Passes on |
|---|---|---|---|---|
| [n-choices-same-seed](n-choices-same-seed) | llama.cpp server | `n` > 1 with a fixed seed returned the same sample for every choice ([fix](https://github.com/ggml-org/llama.cpp/pull/18700)) | b7681 | b7682 |

Run one with `python tools/retro.py retro/SLUG`. It downloads both builds (llama.cpp's own Linux x64 CPU release binaries), runs the case on each and writes `result.json`.

## Writing a case

A case is a folder `retro/SLUG/` with:

- `case.json`: `title`, `engine`, `issue` (URL of the report), `fix` (URL of the fixing pull request), `fix_commit`, `before` and `after` (release tags), `instrument`, and, when the case does not use the default instruments in `out/`, `family` and `models`.
- `case.py`: one function `check(lab)` that returns `{"ok": bool, "expected": ..., "observed": ...}`. `lab` is a [`testnzort.lab.Lab`](../src/testnzort/lab.py): the tokenizer family, the built instruments, and `lab.server(kind, args=...)` to start the engine on one of them.
- `result.json`: written by the runner.
- `notes.md`: only if something needs saying, in particular when the case does not hold.

`python tools/builds_around.py FIX_COMMIT` prints the release tags on either side of a commit.

What makes a case good:

1. **The expected value is known without the engine.** It follows from how the instrument is built (see [docs/instruments.md](../docs/instruments.md)) or from the definition of the reply format, the JSON schema or the grammar in the request. It is never "whatever the fixed build returns".
2. **`ok` is true only when the behaviour is right.** A crash, an HTTP error or a timeout is not ok; the runner records the error text as the observation.
3. **It is the reported bug.** The request reproduces what the report describes. If the case fails before the fix for some other reason, such as an endpoint that did not exist yet, it does not count.
4. **It is small.** One request where one will do, a few seconds per build.

A case that cannot be made to hold is still worth its folder: `notes.md` then says what was tried and what each build returned.

## Another tokenizer family

A bug in the handling of another model family's reply format needs that family's tokenizer and chat template, because the engine picks its parser from the template.

1. Add `src/testnzort/families/NAME.json` (the fields are described at the top of [`tok.py`](../src/testnzort/tok.py)): the URL prefix of the publisher's repository at a pinned revision, the sha256 of each tokenizer file, the licence, and `gguf_pre`, the name llama.cpp gives the pre-tokenizer (the converter's log prints it, and `convert_hf_to_gguf_update.py` lists them). To pair an existing vocabulary with another template, add the template as `NAME.jinja` beside it and name it in `chat_template`.
2. Build into a folder of its own: `testnzort build --family NAME --out out-NAME --hf`, then `testnzort selfcheck --family NAME --quick`.
3. Check the files against llama.cpp's converter, as described in [docs/instruments.md](../docs/instruments.md#the-model-files). Differences in the header are findings to write down.
4. Set `"family": "NAME"` and `"models": "out-NAME"` in `case.json`.

Only byte-level BPE vocabularies (GGUF tokenizer model `gpt2`) are supported today. SentencePiece vocabularies, such as Gemma's, are not.
