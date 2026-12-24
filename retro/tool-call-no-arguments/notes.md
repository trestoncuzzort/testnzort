# Notes

**The build after the fix.** The first tag that contains the fix is b8445, but it has no release and no binaries. b8457 is the first later build that can be downloaded, 19 commits after the fix. The build before, b8429, is 9 commits before it.

**It is the reported cause.** Two variants of the request were run on both builds:

| Reply and tool | b8429 | b8457 |
|---|---|---|
| no argument, two optional parameters (the case) | HTTP 500 | parsed |
| the same tool, called with `review_id` | parsed | parsed |
| no argument, the tool declares no parameters | parsed | parsed |

The fix changes one condition in `common/chat-auto-parser-generator.cpp`: the parser looks ahead for an `<arg_key>` only when the tool has a required parameter. That condition has its old form in b8429 and in the fix's parent commit (900efd531), and its new form in b8457. Another parser change in between (pull request 20424, how the opening reasoning tag is read) does not touch it.

**Tokenizer.** GLM-4.7-Flash's own files. The instrument ends its turn with `<|endoftext|>`, the family's `eos_token`; a real GLM ends a tool-call turn with `<|observation|>`.
