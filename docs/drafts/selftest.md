# Draft: README text for the one-command self-test

*Measured with the default options on GitHub's runners on 2026-12-27: 3 to 7 minutes on 3 or 4 processors. Where it goes: before "Try it", which then becomes the section for people who work on the checks. The line in `docs/design.md`, milestone 7, can then say that the command exists.*

## Test your llama.cpp in one line

Linux (x64, arm64) and macOS (Apple silicon):

```sh
curl -fsSL https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.sh | sh
```

Windows (x64), in PowerShell:

```powershell
irm https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.ps1 | iex
```

Nothing has to be installed first. The line fetches [uv](https://docs.astral.sh/uv/), which brings its own Python, llama.cpp's release build b13642 and a tokenizer; it builds the test models on your machine, runs the checks and ends with a summary: how many checks failed, which of those failures are known bugs of that build, and which are new. The exit code is 0 when nothing new failed.

The programs it downloads are checked against SHA-256 values written in this repository before they run. Everything goes into one folder, `~/.cache/testnzort` (Windows: `%LOCALAPPDATA%\testnzort`). Delete it to undo everything; PATH and shell files are not touched.

To test your own build, give its path:

```sh
curl -fsSL https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.sh | sh -s -- --llama-server /path/to/llama-server
```

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/trestoncuzzort/testnzort/main/selftest.ps1))) --llama-server C:\path\to\llama-server.exe
```

No layers are put on a GPU unless you set the environment variable `TESTNZORT_GPU_LAYERS=999`. `--quick` leaves out the two checks that need the 255-layer model. `--help` lists the other options.

With the package installed (see below), the same command is `testnzort selftest`.
