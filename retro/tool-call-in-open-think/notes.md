# Notes

**Which change fixed it.** The issue was closed on 2026-11-14 by [pull request 32271](https://github.com/ggml-org/llama.cpp/pull/32271), whose commit message says "Fixes #20837". That change only touches the Ministral-3 parser. For the Qwen3.5 template the behaviour changed in [pull request 26252](https://github.com/ggml-org/llama.cpp/pull/26252): b10226 fails this case and b10227, the next build, passes it.

**Where the expected value comes from.** The reply holds a complete call to the declared tool in the format Qwen3.5's template prescribes, and nothing follows it. Until 26252, llama.cpp's own tests expected a tool-call block inside `<think>...</think>` to stay reasoning text when the block was closed and a second call followed. This case does not test that situation: the reasoning is never closed, so the only call the model made would be lost.

**Control.** The same reply with `</think>` between the sentence and the call is parsed correctly by b10226 (one `read_file` call, right arguments). The failure is therefore due to the missing `</think>`, not to the tool, the format or the build.
