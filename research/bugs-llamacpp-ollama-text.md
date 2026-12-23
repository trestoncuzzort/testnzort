# bugs-llamacpp-ollama-text (2026-12-22): engine | issue | fix (merge commit, parent = "before") | one line
llama.cpp | #20837 | #26252 f5919bf45 | Qwen3.x <tool_call> inside open <think> swallowed into reasoning (issue closed later by #32271, which only touches Ministral-3)
llama.cpp | #33752 | #33772 d9fdc03b8, parent 6606b17dd | qwen3-coder empty parameter swallows next one
llama.cpp | #23535 | #24624 a6dff7127, parent 2a6c391a5 | one leading/trailing space stripped from string args
llama.cpp | PR 24667 | 7dad2f1a1, parent e36a602ba | LFM2 args double-escaped
llama.cpp | #20650 | #20764 76f2dc70c, parent 900efd531 | GLM-4.7 call without args gives 500
llama.cpp | #21316 | #21327 af5c13841, parent 277ff5fff | Gemma 4 quote tokens leak into nullable/enum args
llama.cpp | PR 24674 | 91c631b21, parent efb3036c1 | bare <think> prefill: reasoning lands in content
llama.cpp | #23320 | #23506 then #24281 42a0afd59, parent a66d50588 | reasoning_format none: stream loses <think>, non-stream keeps it
llama.cpp | #30787 | #30845 d8d92973c, parent 7879491cf | combining marks split (GPT-4o, Tekken)
llama.cpp | #30905 | #30940 d88040c70, parent e197cef45 | clean_spaces; read of server code: only the echoed prompt field uses llama_detokenize, generated text and /detokenize go piece by piece
llama.cpp | PR 31986 | 98f870c22, parent 2e2f5a037 | SPM prepend_scheme first ignored: space token after each special token
llama.cpp | #21423 | #21488 4aa962e2b, parent 941146b3f | Gemma 4 byte tokens dropped on output
Ollama | PR 15844 | ec9b4e9e4, parent 4656a07e5 | multi-regex BPE split duplicates earlier prompt text
Ollama | #15457 | #15467 fdfe9cec9, parent 951786460 | parallel tool call index always 0
Ollama | #15229 | #15232 de9673ac3, parent 96b202d34 | Gemma 4 byte fallback characters dropped
Ollama | #20181 | #20182 07bf76bd3, parent 0970e1e71 | /v1/responses drops text next to tool calls
Ollama | PR 19110 | 79cc77e5a, parent d67beda5b | Anthropic stream loses second thinking segment
Ollama | PR 14477 | d98dda467, parent d69ddc1ed | qwen3 call inside open thinking not parsed
Ollama | #13705 | #13905 e0f03790b, parent 3ab842b0f | Ministral nested args: 500
Ollama | #16792 | #16878 | /api/generate renders with Go template, /api/chat with Jinja
Spare: llama.cpp 32271, 30960, 35163, 22827, 26960, 30533, 20385; Ollama 14825, 17225, 20569, 15098, 17250. Left out: Ollama 15553 (gemma4 no-think renderer; reverted same day by 15556).
