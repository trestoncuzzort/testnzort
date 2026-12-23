"""Checks that need a real tokenizer family. They run when the files are present (see `testnzort build`), or when
TESTNZORT_FETCH=1 allows downloading them."""
import hashlib
import os

import pytest

from testnzort import chat as C
from testnzort import selfcheck as S
from testnzort import tok as T

CACHE = os.environ.get("TESTNZORT_CACHE") or os.path.join(os.path.dirname(__file__), "..", ".cache")


@pytest.fixture(scope="module")
def fam():
    path = os.path.join(CACHE, "tokenizers", "qwen3")
    if not os.path.exists(os.path.join(path, "tokenizer.json")):
        if os.environ.get("TESTNZORT_FETCH") != "1":
            pytest.skip("tokenizer files not present; set TESTNZORT_FETCH=1 to download them")
        path = T.fetch_family("qwen3", CACHE)
    return T.load_family(path, "qwen3")


def test_family_facts(fam):
    assert fam.vocab == 151669 and len(fam.added) == 26
    assert fam.added_text[fam.eos] == "<|im_end|>" and fam.bos is None


def test_stand_ins_are_single_tokens_and_do_not_collide(fam):
    g = T.make_glyphs(fam)
    used = list(g.emit.values()) + list(g.shown.values()) + [g.fill, g.sep]
    assert len(set(used)) == len(used) == 2 * len(fam.added) + 2
    assert not set(used) & set(fam.added)
    for t in list(g.emit.values()) + [g.fill, g.sep]:
        ch = fam.decode([t])
        assert fam.encode(ch * 50) == [t] * 50
        assert fam.encode("word" + ch + "word") == fam.encode("word") + [t] + fam.encode("word")
    for s in fam.added:                                       # special -> shown -> emit -> special
        assert g.cycle[g.cycle[g.cycle[s]]] == s


# sha256 of the prompts Hugging Face transformers 5.27.1 renders with this template (first 16 hex digits)
PINNED = {"plain": "0682c6a781ca8335", "tools": "dd75c139f6743384", "no-thinking": "e1f68102b593e1cf"}
MESSAGES = [{"role": "system", "content": "You are a test."}, {"role": "user", "content": "Read me back, please: 12345"}]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


@pytest.mark.parametrize("name,kw", [("plain", {}), ("tools", {"tools": TOOLS}), ("no-thinking", {"enable_thinking": False})])
def test_reference_rendering_matches_transformers(fam, name, kw):
    text = C.render(fam, MESSAGES, **kw)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == PINNED[name]


def test_selfcheck_passes(fam):
    assert S.selfcheck(fam, quick=True)


# The build is deterministic: the same three files, byte for byte, on every machine tried so far.
DIGESTS = {
    "dice-qwen3.gguf": "2c47977ed77490f66644df103a36febf3fba97e9cef320b621d8b376eed88111",
    "mirror-qwen3.gguf": "14d41ea1c1ea011e330390ebb88f33e44824b9296638dcf62cf0915bb2e9c14b",
    "actor-qwen3.gguf": "0afac48460ac024429e7efa8efdbb1fc774214b9e184d08c4d7fa69864203739",
}


def test_build_is_reproducible(fam, tmp_path):
    from testnzort.build import build_all
    manifest = build_all(fam, str(tmp_path))
    got = {e["gguf"]: e["gguf_sha256"] for e in manifest["instruments"].values()}
    assert got == DIGESTS
