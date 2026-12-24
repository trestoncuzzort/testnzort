The server is started with `--reasoning-format none`. With the default setting neither b8234 nor b8235 gets as far as
a finish chunk on this request: for the Qwen3 template the reply parser of these builds puts the dice's digits in
`reasoning_content`, and when `max_tokens` ends the reply it returns error 500, "Failed to parse input at pos 8". The
same happens with `n` 1 and without streaming, so it is a separate fault and not the one this case is
about. The flag changes only how the reply text is split; the finish chunk is written by the code the fix changed.
