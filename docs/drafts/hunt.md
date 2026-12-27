# Draft for docs/findings.md: twenty-three findings of a search through llama.cpp's server

Text for `docs/findings.md`, one paragraph per finding, and a few lines for the README at the end. Everything was run on llama.cpp
b13642 (Linux x64, CPU release). None of these is reported to llama.cpp as of 2026-12-27. "First bad build" is given where two
neighbouring builds were run; "not known" means only that an older build named there shows it too.

## Sampling

**Mirostat measures the surprise after its own cut.** Mirostat keeps the text at a chosen level of surprise: it cuts off tokens that
are too surprising, draws one, and moves the cut by how far that token's surprise was from the target. The paper defines surprise under
the model's distribution (arXiv 2007.14966, definition 1). llama.cpp renormalizes what the cut left and measures there, where every
token looks less surprising. On the dice, with version 1 (target 2.2, rate 1), the token `1` has 2.32 bits under the model and 1.32 after
the cut; the next step should keep two tokens and keeps three. Every one of 8 seeds follows the wrong rule in version 1, and in version 2
the 5 of 8 in which the two rules give different cuts. The first step of both versions is right. b7750 has it too.
Checks: `dice.mirostat-1.second-step`, `dice.mirostat-2.second-step`; controls: `dice.stated.mirostat-1`, `dice.stated.mirostat-2`.

**With a grammar, mirostat also counts tokens that were never written.** llama.cpp first draws without the grammar and draws again if the
grammar refuses the token. The refused draw has already moved mirostat's cut. The paper has no grammar in it; that a refused draw is no
word of the text is our reading of "sample the next word". With a grammar that forbids `0`, 8 of 12 first tokens were drawn with a moved
cut, all of them where the refused draw was `0`. A grammar that refuses nothing leaves the cut alone. b7750 has it too.
Check: `dice.mirostat-2.grammar`; control: `dice.mirostat-2.wide-grammar`.

## Schemas and tool calls

**A quotation mark or a backslash in a `pattern` breaks the JSON.** A string schema with the pattern `^1"2$` gives the reply `"1"2"`,
which is not JSON. With a backslash the reply parses, as another text: `"1\n"` is a 1 and a line break, not a 1, a backslash and an n.
RFC 8259, section 7, says both characters must be escaped. The same two texts given as `const` come out right.
Checks: `schema.pattern.quote`, `schema.pattern.backslash`; controls: `schema.const.quote`, `schema.const.backslash`.

**A number like 1e-07 is turned into another number.** Under `{"type": "number"}`, and in a tool call's number argument, the grammar
allows no exponent that starts with 0. JSON does (RFC 8259, section 6: an exponent is one or more digits), and Python writes `1e-07`. A
model that writes it is stopped at the 0 and has to go on with something else: our instrument ends up at `1e-0`, which is 1, or at 1e-16,
1e-32 or 1e-37, depending on the family's tokens. What comes out is valid JSON, so nothing reports an error. `1e-7` is right, and so are
LFM2.5's tool calls, which have a number rule of their own. b7681 has it too.
Checks: `schema.number.exponent-07`, `actor.number.exponent-07`; controls: `schema.number`, `actor.number-argument`, which write 1e-7.

## Replies

**`top_logprobs: 0` switches the records off.** OpenAI's API description allows 0 to 20 there and returns records whenever `logprobs` is
true; 0 only means no alternatives. The reply of llama.cpp's chat endpoint then has no `logprobs` field, and the stream has none either. With 1 all records are
there. b9704 is right and b9707 is wrong.
Check: `actor.logprobs.top-0`; control: `actor.logprobs.top-1`.

**An empty message comes back as markup.** If a reply holds only the format's markers, for example `<think>\n\n</think>\n\n`, the message
is empty, and the streamed reply says so. The plain reply returns the markers as `content`. It happens when a reply is cut right after an
empty thought. Seven families; Qwen3-Coder's format has no such markers. b7681 has it too.
Check: `actor.empty-message.plain`; controls: `actor.markers-only`, `actor.markers-and-text`.

**A stop string that ends in a space can be missed before an emoji.** Many tokenizers put the space and the first bytes of an emoji into
one token. The server waits with that token until the character is complete, and then no longer looks far enough back for the stop
string. The stop string `"\n- "` does not stop `List:\n- 🦙 llama`; it does stop the same list with a word there. b7681 has it too.
Check: `actor.stop.split-character`; controls: `actor.stop.whole-character`, `actor.stop.list`.

**The end of a streamed reply can be lost at the token limit.** Text that might be the start of a stop string is held back. If the token
limit then ends the reply, the plain reply contains that text and the stream never sends it: `one two three STOP` with the stop string
`STOPPED` arrives as `one two three`. b7681 has it too.
Check: `actor.limit.held-text`; control: `actor.stop.absent`.

## Prompts

**GLM-4.7: a tool result sent as text parts is lost.** OpenAI's API allows a tool message's content to be a list of text parts. The model
then gets an empty `<tool_response></tool_response>`. As a string the same result arrives. b10835 is right, b10837 is wrong (commit
5202104b5). The check asks only that the text is in the prompt, since no definition says how a list should be printed.
Check: `mirror.tool-result.parts`; control: `mirror.tool-result`.

**An empty last assistant message removes the assistant's turn.** The server continues a last assistant message (`--prefill-assistant`).
If that message is empty, the prompt ends after the user's turn, and the model has to guess whose turn it is. All eight families. b9198 is
right, b9200 is wrong (commit 39cf5d619).
Check: `mirror.prefill.empty`; control: `mirror.prefill`.

**GLM-4.7: a prefilled answer with thinking off gets an extra empty thought.** The publisher's template closes the thought with a bare
`</think>`; the server writes `</think><think></think>` before the prefilled text. Same commit as above. We have not measured whether the
model's answers change.
Check: `mirror.prefill.no-thinking`; control: `mirror.prompt.no-thinking`, which has the bare tag.

**gpt-oss: `null` in an enum is refused with HTTP 500.** A tool parameter with `"type": "string", "enum": ["low", "high", null]` is valid
JSON Schema. The template joins the values, and llama.cpp's template engine cannot join `null`. b7755 is right, b7756 is wrong (commit
c15395f73).
Check: `mirror.tool-schema.enum-null`; control: `mirror.tool-schema.enum`.

**gpt-oss: the schema `true` is refused with HTTP 500.** JSON Schema defines `true` as the same as `{}`, which works. This never worked:
b7755 refused it too, with HTTP 400.
Check: `mirror.tool-schema.true`; control: `mirror.tool-schema.empty`.

**Qwen3, Qwen3-Coder and Kimi K2: the text `</s>` becomes a control token.** In these vocabularies `</s>` is an ordinary entry, and for
this text the publisher's tokenizer does not use it; it writes `</`, `s`, `>`. llama.cpp marks it as an end-of-text token and matches it in the prompt, so
`<s>old</s> new`, plain HTML, reaches the model with a control token inside. `<b>old</b> new` is right. b8109 is right, b8110 is wrong
(commit 237958db3). The claim is about the prompt only.
Check: `mirror.text.closing-s-tag`; control: `mirror.text.html`.

## `/v1/messages`, `/v1/responses` and prefilled answers

**A prefilled answer is repeated in the whole reply.** If the last message is the assistant's, the server continues it. Its option `echo`,
off by default, decides whether the reply repeats the given text. The streamed reply keeps to that; the whole reply always repeats it, so
a client that appends the reply to its own text gets it twice. Chat completions and `/v1/messages`, all eight families. b9198 is right,
b9200 is wrong.
Checks: `api.chat.prefill-whole`, `api.messages.prefill-whole`; controls: `api.chat.prefill-stream`, `api.messages.prefill-stream`,
`api.chat.prefill-echo`.

**`/v1/messages` drops documents.** A `document` block is part of Anthropic's API. The server leaves it out of the prompt and answers
HTTP 200, so the model answers without the document. The check accepts a refusal; it does not accept silence.
Check: `api.messages.document`; control: `api.messages.text-blocks`.

**`/v1/messages` ignores `output_config.format`.** A schema given there has no effect, and no error says so. The same schema in the
`text.format` of `/v1/responses` is followed.
Check: `api.messages.schema`; control: `api.responses.schema`.

**`instructions: null` on `/v1/responses` adds an empty system message.** OpenAI's API allows null there. In Qwen3's format the prompt
grows from 12 to 17 tokens. Where the template has a system prompt of its own, the empty message takes its place: Kimi K2's prompt
shrinks from 61 to 46 tokens. gpt-oss and LFM2.5 are not affected.
Check: `api.responses.instructions-null`; controls: `api.responses.plain`, `api.responses.instructions`.

**`/v1/responses` changes the id of a tool call.** Kimi K2 writes the id of each call itself, `functions.get_weather:0`, and its template
prints the ids of earlier calls. The endpoint returns `call_functions.get_weather:0`, so on the next turn the model reads an id that it
did not write. `/v1/messages` returns the model's own. Checked in Kimi K2 only; in the other seven families the model writes no id.
Check: `api.responses.call-id`; control: `api.messages.call-id`.

**A refusal in the history is refused.** An assistant message with a part of the type `refusal`, as OpenAI's own models return it, gives
HTTP 400 on `/v1/responses`. Only a conversation that began with another provider contains one.
Check: `api.responses.refusal`; control: `api.responses.history`.

**`n_keep` above the prompt's length also keeps the reply's beginning.** When the context is full, the server keeps the first `n_keep`
tokens "from the prompt" and drops half of the rest. With a prompt of 10 tokens and `n_keep` 100, 90 tokens of the reply stay for good.
llama.cpp's own `llama-completion` limits the number to the prompt's length.
Check: `state.n-keep.more`; controls: `state.n-keep.part`, `state.n-keep.whole`.

## Two sentences in the server's README

These are faults in the text. What the server does is sensible.

**The defaults of `/v1/messages`.** The README says temperature 1.0 and top_p 1.0. With the same seed, a request without the two fields
gives the reply of 0.8 and 0.95, the server's general defaults.
Check: `api.messages.readme-defaults`; control: `api.messages.sampling-fields`.

**`tokens_cached`.** The README says it is the number of the prompt's tokens that could be re-used. On a new prompt of 40 tokens with a
reply of 8, where nothing can be re-used, it is 47: the number of tokens in the slot. `timings.cache_n` is what the sentence describes.
Check: `actor.readme.tokens-cached`; control: `actor.cache-counts`.
