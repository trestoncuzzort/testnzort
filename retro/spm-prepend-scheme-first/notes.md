There is no Linux release between b12738 and b12751, which are 13 commits apart. One other commit among them changes the tokenizer code (532d67426, "implement Metaspace prepend_scheme always for BPE"); it is about BPE vocabularies, and this one is SentencePiece.

Hugging Face's `tokenizers` library, given the same pieces and a `Metaspace` pre-tokenizer, returns the expected tokens for "first" and for "always".
