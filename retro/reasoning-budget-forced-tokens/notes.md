The case holds. These extra runs, made once by hand with the same script, show that it is the reported bug.

- **The junk is the reported junk.** b9077 answers with `'/'''''/''''/'` where the message belongs; the issue quotes `*'/'''''/''''/'*`.
- **It starts where the report says.** The reporter found b9019 good and b9020 bad. On b9020 the case returns the same junk. b9019 writes the message, but one word later and with the answer's first word missing, so this strict check is not ok there either. The commit in b9020 also changed the start and end tags from the template's text, line breaks included, to the bare tags, which fits a count that starts and ends elsewhere.
- **The model does not write the junk.** b9077 without the budget flags returns the script as written, still inside its think block.
- **It depends on the sampler settings.** b9077 passes with the server's default samplers, and with `--temp 0`. The report's `--temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.0` is needed.

There is no b9078 tag, so b9077 and b9079 are neighbouring builds.
