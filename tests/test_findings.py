"""The checks of findings.py, without an engine: their references against values worked out by hand, and the known list."""
import json
import re

import numpy as np
import pytest

from testnzort import cli
from testnzort import findings as H
from testnzort import samplerlaws as R
from testnzort import selftest as T
from testnzort import servercases as C
from testnzort import serverchecks as V

X = np.log([.4, .3, .2, .1])


def test_mirostat_moves_by_the_surprise_it_is_given():
    assert H.surprise(X, 0) == pytest.approx(1.3219, abs=1e-4)                       # -log2 0.4
    assert H.surprise(R.mirostat2_cut(X, 2.0), 0) == pytest.approx(0.8074, abs=1e-4)      # after the cut: -log2 (0.4 / 0.7)
    assert H.mirostat_mu(4.0, 3.0, 2.0, 0.5) == pytest.approx(3.5)                   # one bit too surprising, half of it taken off


def test_each_pattern_allows_the_text_it_is_judged_by():
    assert set(H.PATTERNS) == set(C.ESCAPED)
    for name, regex in H.PATTERNS.items():
        assert re.search(regex, C.ESCAPED[name][1])


def test_a_stop_string_that_ends_inside_a_split_character_is_found_in_the_bytes():
    llama = "🦙".encode()

    class Script:
        class fam:
            eos = 0

        def bytes(self, t):
            return [b"", b"List:", b"\n", b"-", b" " + llama[:2], llama[2:]][t]
    assert V.cut_reply(Script(), [1, 2, 3, 4, 5, 0], ["\n- "], 9) == {"text": "List:", "end": "word", "words": {"\n- "}, "tokens": 4}


def test_a_failure_of_one_family_is_not_expected_of_another():
    entries = {f: cli.load_known(T.known_file(), f) for f in ("qwen3", "glm47", "gpt-oss", "lfm2.5", "kimi-k2")}
    assert [f for f, k in entries.items() if "mirror.tool-result.parts" in k] == ["glm47"]
    assert [f for f, k in entries.items() if "mirror.tool-schema.true" in k] == ["gpt-oss"]
    assert [f for f, k in entries.items() if "api.responses.call-id" in k] == ["kimi-k2"]
    assert {f: k["schema.number.exponent-07"]["observed"] for f, k in entries.items()} == {
        "qwen3": 'the reply is 1e-0"', "glm47": 'the reply is 1e-37"', "gpt-oss": 'the reply is 1e-16"', "lfm2.5": 'the reply is 1e-32"', "kimi-k2": 'the reply is 1e-0"'}


def test_every_entry_says_whether_it_is_reported():
    with open(T.known_file(), encoding="utf-8") as f:
        for cid, e in json.load(f).items():
            assert cid.startswith("_") or "github.com" in e["why"] or "not reported to llama.cpp as of" in e["why"], cid
