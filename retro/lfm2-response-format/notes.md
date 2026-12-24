Control for the cause: the same `check()` on the build before the fix (b9589) with the Qwen3 actor passes. That build does enforce `response_format` on `/v1/chat/completions`; only the LFM2/LFM2.5 handler dropped it.

The number in the constrained reply (270 on b9590) has no meaning. The actor is trying to write the prose, and the grammar leaves it the nearest allowed token at each step, so only the shape of the object is checked.
