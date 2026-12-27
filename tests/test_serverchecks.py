"""The further server checks, without an engine: their references against values worked out by hand, and their tables."""
import math

import numpy as np
import pytest

from testnzort import samplerlaws as R
from testnzort import servercases as C
from testnzort import serverchecks as V
from testnzort import suite as S
from testnzort.gbnf import Grammar

P = np.array([.4, .3, .2, .1])
X = np.log(P)


def kept(x):
    return [i for i, v in enumerate(x) if v > R.GONE]


def test_truncating_samplers_keep_the_tokens_worked_out_by_hand():
    assert kept(R.top_k(X, 2)) == [0, 1]
    assert kept(R.top_p(X, .6)) == [0, 1]                    # .4 is not enough, .4 + .3 is
    assert kept(R.min_p(X, .4)) == [0, 1, 2]                 # at least .16
    assert kept(R.xtc(X, .15)) == [2, 3]                # of the three above .15 only the least likely stays
    entropy = -sum(p * math.log(p) for p in P)
    nearest = min(range(4), key=lambda i: abs(-math.log(P[i]) - entropy))
    assert kept(R.typical(X, .05)) == [nearest]


def test_a_threshold_that_is_met_exactly_is_refused():
    with pytest.raises(R.Edge):
        R.top_p(X, .7)
    with pytest.raises(R.Edge):
        R.xtc(X, .2)


def test_mirostat_cuts_at_the_surprise_worked_out_by_hand():
    assert kept(R.mirostat2_cut(X, 2.0)) == [0, 1]                             # 1.32 and 1.74 bits; the third has 2.32


@pytest.mark.parametrize("text, longest, language", [
    ("root ::= [1-3]", 2, {"1", "2", "3"}),
    ('root ::= "a" [bc]? | "d"{2}', 3, {"a", "ab", "ac", "dd"}),
    ('root ::= x x\nx ::= "a" | "b"', 3, {"aa", "ab", "ba", "bb"}),
    ("root ::= [^a-c]+", 2, {"d", "dd"}),
])
def test_the_grammar_reader_gives_the_language_worked_out_by_hand(text, longest, language):
    assert Grammar(text).language("abcd123" if "^" not in text else "abcd", longest) == language


def test_the_written_references_for_two_bounds_hold_exactly_their_numbers():
    byte = Grammar('root ::= "0" | [1-9] [0-9]? | "1" [0-9] [0-9] | "2" [0-4] [0-9] | "25" [0-5]')
    assert byte.language("0123456789", 4) == {str(n) for n in range(256)}


def test_the_tables_name_each_case_once():
    laws = C.sampler_cases(R, np.concatenate([np.log([.30, .20, .15, .10, .08, .06, .05, .03, .02, .01]), np.full(90, -40.0)]), list(range(10)), lambda ch: 50)
    for names in ([c[0] for c in laws], [c[0] for c in C.CUTS], [n for n, _ in C.PROMPTS], [c[0] for c in C.CONSTRAINED]):
        assert len(names) == len(set(names)) and names


class Letters:
    """A script whose tokens are given as bytes."""
    class fam:
        eos = 0

    def __init__(self, *tokens):
        self.tokens = [b"", *tokens]

    def bytes(self, t):
        return self.tokens[t]


def test_a_reply_is_cut_before_the_first_stop_string_and_a_stop_wins_over_the_limit():
    s, ids = Letters(b"one", b" tw", b"o th", b"ree"), [1, 2, 3, 4, 0]
    assert V.cut_reply(s, ids, [], 9) == {"text": "one two three", "end": "eos", "words": {""}, "tokens": 5}
    assert V.cut_reply(s, ids, [], 2) == {"text": "one tw", "end": "limit", "words": {""}, "tokens": 2}
    assert V.cut_reply(s, ids, ["two"], 3) == {"text": "one ", "end": "word", "words": {"two"}, "tokens": 3}
    assert V.cut_reply(s, ids, ["o t", "e t"], 9)["text"] == "on"                     # both have ended by token 2 or 3; the earlier place counts
    assert V.cut_reply(s, ids, ["three!"], 9)["text"] == "one two three"


def test_the_new_groups_are_registered():
    assert set(S.INSTRUMENTS_OF) == set(S.GROUPS) and {"schema", "api"} <= set(S.NATIVE_ONLY)
