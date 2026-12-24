"""The Hindi syllable दी is a letter (U+0926) and a combining mark (U+0940). The splitting pattern in gpt-oss's
tokenizer.json lists marks (\\p{M}) in the same classes as letters, so the two characters stay in one piece, and the
vocabulary has one token for that piece. Before the fix llama.cpp's version of the pattern left \\p{M} out: the mark
became a piece of its own, which no merge can join to the letter again.

The same letter without its mark is sent as a control: it must be right on both builds."""

LETTER, SYLLABLE = "\u0926", "\u0926\u0940"


def check(lab):
    expected = {"letter": lab.fam.encode(LETTER), "syllable": lab.fam.encode(SYLLABLE)}
    assert expected == {"letter": [2587], "syllable": [25589]}     # the publisher's tokenizer; the ids the report gives
    with lab.server("dice") as srv:
        observed = {k: srv.post("/tokenize", {"content": s, "add_special": False})["tokens"]
                    for k, s in (("letter", LETTER), ("syllable", SYLLABLE))}
    return {"ok": observed == expected, "expected": expected, "observed": observed}
