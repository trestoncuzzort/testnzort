# bugs-vllm-sglang (all opened via GitHub API 2026-12-22; nothing was run)
V=https://github.com/vllm-project/vllm/pull S=https://github.com/sgl-project/sglang/pull
## Cases
V/51866 (issue 51226) CPU sampler drops seed when any batch peer is unseeded; 2f41c894e3
V/48674 (issue 44319) "true" and " true" collide in completions top_logprobs dict; dcfebf93f4
V/47815 streamed echo text_offset shifted by prompt length; 50708f95ae
V/61876 echo returns untruncated prompt for token-id prompts; d74f4180cd (parent CPU wheel exists)
V/51899 (issue 44701) LoRA name equals cache_salt -> same block hash; 765872e7ed
V/59335 (issue 42125) LoRA name re-pointed to new path reuses old KV; c055c1e075
V/58583 (issue 37737) streamed logprobs lost for parser-suppressed chunks; f339e0e757
V/56270 (issue 56263) deepseek_v3 non-streaming drops text after tool call; 81f7c69577
V/58939 n>1 non-streaming shares parser, kimi ids count across choices; 027b6f3a22
V/60307 (issue 60302) batch chat ignores server default penalties; d77cf81156
V/47384 batch chat logprob tokens become token_id:N; 18f658bb31 (parent CPU wheel exists)
V/47680 (issue 35832) prompt_logprobs ignores logprobs_mode=raw_logits; 41ea2dd44a
S/23653 llguidance stale grammar mask applied to plain requests; 8a9f2aa116
S/41916 top-p applied after top-k renormalization on min-p/spec paths; 71ef675ff5
S/53941 (issue 53905) sampled logprob underflows to -3.4e38; 7d8e061e5e
S/22549 (issue 22510) --incremental-streaming-output garbles chat stream; 1f8df97054
S/46053 (issue 45953) GLM non-streaming drops call when name ends in newline; 1442917b4a
S/46937 /v1/messages drops cache_salt; 5008726431
S/48446 shared sampling_params: one truncated prompt truncates peers; c7d154f910
S/38604 logprobs bytes wrong for UTF-8 fragment tokens; 111b905bd1
## Spares (fixed, not in the 20)
V/47696 chunked embeddings drop cache_salt (metric only); V/52311 bad_words off by one, MRv2+spec, GPU; V/34875 empty logprob strings (parent CPU wheel exists); V/62691 echo after text truncation; V/73015 echo+return_token_ids; S/28601 stream logprobs vanish with parser; S/47020 penalties ignored under DFLASH/DSPARK, GPU; S/56325 GLM streams undefined tools; S/36691 minimax-m2 stream; S/44207 Rust /generate drops extra_key
## RFC 53194 rows: merged 47696, 51444, 44701 via 51899, 42125 partly via 59335. Closed unmerged 51818, 44097, 40041, 44706, 45549. Open 51748. 42119 closed as stale.
