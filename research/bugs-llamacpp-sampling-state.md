# bugs-llamacpp-sampling-state (all opened 2026-12-22; P = https://github.com/ggml-org/llama.cpp)
P/issues/27972 -> P/pull/27196 (2026-10-20): logprob 0.0 for every drafted token; CPU test in PR
P/pull/30666 (2026-10-19, f174553e): checkpoint of an unrelated prompt restored; tinygemma3 CPU test in PR
P/issues/30366 -> P/pull/30367 (2026-11-15): slot KV reused after /lora-adapters change; stories15M CPU
P/issues/30129 -> P/pull/32434 (2026-11-17): RAM prompt cache restores KV of other LoRA scale; stories15M CPU
P/issues/20532 -> P/pull/20671 (2026-03-17): stale SWA checkpoint corrupts prompt tail (gpt-oss)
P/pull/26004 (2026-10-08): checkpoints lost over slot save/restore; cache_n; tinygemma3 CPU test
P/pull/18700 (2026-01-09): n>1 children share the seed, identical choices
P/issues/29451 -> P/pull/29486 (2026-10-20): completion_tokens counts one choice for n>1
P/pull/20226 (2026-03-08): final stream chunk index always 0 for n>1
P/issues/31805 -> P/pull/31834 (2026-11-10): allOf plain types -> {} grammar
P/issues/10732 -> P/pull/28697 (2026-11-09): response_format.schema ignored
P/pull/24377 (2026-06-10): LFM2 handler ignores json_schema
P/issues/35187 -> P/pull/35194 (2026-12-22): Kimi K2 handler ignores json_schema; stories260K repro
P/issues/33897 -> P/pull/33927 (2026-12-07): properties+oneOf -> tool call may only be empty
P/issues/21262 -> P/pull/21543 (2026-04-09): --grammar-file ignored by server
P/issues/22717 -> P/pull/22740 (2026-05-08): reasoning budget +inf logit -> junk tokens
P/issues/31160 -> P/pull/31350 (2026-10-29): draft-mtp,ngram-mod corrupt output, CUDA
P/issues/25992 -> P/pull/28604 (2026-09-08): other requests' answers, HIP iGPU
P/issues/8971 -> P/pull/10019 (2024-10-23): prompt tokens missing from penalties
https://github.com/nace-ai/kapitsa/issues/1286 -> pull/1289 + pull/1287 (2026-11-16): top_k clamped to 32, Metal only
Left out: 29652/29813 Ling3 (same class), 32015 (acceptance only), 30141 (no server trigger), 28992/30580 (reuse/speed), 27148 + 27311 + 28058 (open), 29002 (reporter's harness bug), 25388 (server not affected), 33855/30256 (no merged fix)
lcpp-sampling.git here is a partial clone used for git log only.
