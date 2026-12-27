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


# The build is deterministic: the same files, byte for byte, on every machine tried so far.
DIGESTS = {
    "dice-qwen3.gguf": "f8992bcdbba2750f7c8ae0e339c613a372e01cf236f04a31ab0f8c5a223f4e9b",
    "walk-qwen3.gguf": "d81b773f19190d430ed15fea337c2a62708b31dba30eda93eb6e19464ba27054",
    "mirror-qwen3.gguf": "e7501c2918125b38e0f1d364ed465cb4c90971c1620e0eca56ade11d819e3ccd",
    "actor-qwen3.gguf": "883ae4e61613ade6cecdea2f615cb47e19978c5f210f17eacd7bea977ef982e6",
    "hybrid-qwen3.gguf": "ba2594a91c597b24ed3344e7f4455f74d31b2ffad21f8e28d51e0ea733fa048b",
    "moe-qwen3.gguf": "eb702d430b7a39d8c2d367e47b231f2e8fd2efa51486163c80d6b44888c90406",
    "window-qwen3.gguf": "6ed7ea21a6ae6cc744fb49f68735f3dcbebaaba8b27422ae8c32b6b678522acc",
}


def test_build_is_reproducible(fam, tmp_path):
    from testnzort.build import build_all
    manifest = build_all(fam, str(tmp_path))
    got = {e["gguf"]: e["gguf_sha256"] for e in manifest["instruments"].values()}
    assert got == DIGESTS
