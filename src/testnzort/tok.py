"""The tokenizer side of an instrument: a real model family's tokenizer files, read with the `tokenizers` library.

An instrument carries a real family's vocabulary and chat template so that an engine treats it exactly like a model
of that family: same tokenizer code path, same template, same reply parser.
"""
from __future__ import annotations

import hashlib
import json
import os
import unicodedata
import urllib.request
from dataclasses import dataclass, field

from tokenizers import Tokenizer

# Tokenizer files are fetched from the model publisher at a pinned revision and checked against these digests.
FAMILIES = {
    "qwen3": {
        "source": "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/",
        "license": "Apache-2.0",
        "gguf_pre": "qwen2",
        "files": {
            "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
            "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
        },
    },
}

# Stand-in characters. Tokenizers in the GPT-2 family split every numeric character off on its own before merging,
# so numeric characters cannot fuse with their neighbours; they are tried first. Rare capital letters follow.
# pick_glyphs() checks each candidate against the tokenizer at hand.
_LETTER_BLOCKS = [(0x0531, 0x0557), (0x10A0, 0x10C6), (0x0391, 0x03AA), (0x0410, 0x0430), (0x05D0, 0x05EB), (0x13A0, 0x13F5)]
_NEIGHBOURS = [("", ""), ("a", "b"), (" ", " "), ("1", "2"), ("\n", "\n"), (".", ","), ("{\"", "\":"), ("x ", " y"), ("A", "Z")]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_family(name: str, cache_dir: str) -> str:
    """Download a family's tokenizer files (once) and verify them. Returns the folder."""
    spec = FAMILIES[name]
    out = os.path.join(cache_dir, "tokenizers", name)
    os.makedirs(out, exist_ok=True)
    for fname, digest in spec["files"].items():
        path = os.path.join(out, fname)
        if not os.path.exists(path):
            req = urllib.request.Request(spec["source"] + fname, headers={"User-Agent": "known-answer-test-client"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                f.write(r.read())
            os.replace(path + ".part", path)
        got = _sha256(path)
        if got != digest:
            raise ValueError(f"{path}: sha256 {got} does not match the pinned {digest}")
    return out


@dataclass
class Family:
    """A tokenizer with what the instruments need to know about it."""
    name: str
    path: str
    tok: Tokenizer
    vocab: int
    added: list[int]              # every added token id (specials and control strings such as <tool_call>)
    added_text: dict[int, str]
    added_special: dict[int, bool]
    bos: int | None
    eos: int
    pad: int
    eos_text: str
    chat_template: str
    gguf_pre: str
    config: dict = field(repr=False, default_factory=dict)
    raw: dict = field(repr=False, default_factory=dict)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def ids(self) -> dict:
        """Token ids for a model config. A family without a BOS token gets its pad token there, as its real models do."""
        return {"bos": self.pad if self.bos is None else self.bos, "eos": self.eos, "pad": self.pad}


def load_family(path: str, name: str | None = None) -> Family:
    raw = json.load(open(os.path.join(path, "tokenizer.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8"))
    tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))

    def tid(key):
        v = cfg.get(key)
        if isinstance(v, dict):
            v = v.get("content")
        return (tok.token_to_id(v), v) if v else (None, None)

    added = sorted(raw.get("added_tokens", []), key=lambda a: a["id"])
    eos, eos_text = tid("eos_token")
    pad, _ = tid("pad_token")
    bos, _ = tid("bos_token")
    if eos is None:
        raise ValueError("tokenizer has no eos_token")
    template = cfg.get("chat_template")
    jpath = os.path.join(path, "chat_template.jinja")
    if template is None and os.path.exists(jpath):
        template = open(jpath, encoding="utf-8").read()
    if isinstance(template, list):
        template = next(t["template"] for t in template if t["name"] == "default")
    name = name or os.path.basename(os.path.normpath(path))
    return Family(
        name=name, path=path, tok=tok, vocab=tok.get_vocab_size(with_added_tokens=True),
        added=[int(a["id"]) for a in added], added_text={int(a["id"]): a["content"] for a in added},
        added_special={int(a["id"]): bool(a.get("special")) for a in added},
        bos=bos, eos=eos, pad=pad if pad is not None else eos, eos_text=eos_text, chat_template=template or "",
        gguf_pre=FAMILIES.get(name, {}).get("gguf_pre", "default"), config=cfg, raw=raw)


def _candidates():
    for cp in range(0x80, 0x10000):
        if unicodedata.category(chr(cp)).startswith("N"):
            yield chr(cp)
    for lo, hi in _LETTER_BLOCKS:
        for cp in range(lo, hi):
            yield chr(cp)


def pick_glyphs(fam: Family, count: int, *, isolated: bool = True, exclude: tuple = ()) -> list[int]:
    """`count` token ids of single characters to serve as stand-ins.

    isolated=True keeps only characters that tokenize alone next to a set of typical neighbours and next to
    themselves; that is needed for stand-ins a client writes into a prompt. Stand-ins the model only emits do not
    need it.
    """
    out, banned = [], set(fam.added) | set(exclude)
    for ch in _candidates():
        ids = fam.encode(ch)
        if len(ids) != 1 or ids[0] in banned or fam.decode(ids) != ch or ids[0] in out:
            continue
        if isolated:
            near = _NEIGHBOURS + [(ch, ch)]
            if not all(fam.encode(left + ch + right) == fam.encode(left) + ids + fam.encode(right) for left, right in near):
                continue
        out.append(ids[0])
        if len(out) == count:
            return out
    raise ValueError(f"only {len(out)} usable stand-in characters found, {count} needed")


@dataclass
class Glyphs:
    """The stand-in characters of a register model for one family."""
    cycle: dict[int, int]      # special -> A, A -> B, B -> special
    emit: dict[int, int]       # special token id -> id of the character to write in a prompt to make the model emit it
    shown: dict[int, int]      # special token id -> id of the character the model emits when it reads that special
    fill: int                  # a neutral character that always tokenizes alone, for padding
    sep: int                   # another one, used to wall off the start of a script

    def to_json(self) -> dict:
        return {"emit": {str(k): v for k, v in self.emit.items()}, "shown": {str(k): v for k, v in self.shown.items()},
                "fill": self.fill, "sep": self.sep}


def make_glyphs(fam: Family) -> Glyphs:
    """Choose the stand-ins. The characters that are safest inside text go to the tokens a script needs most:
    the separator, the filler, end-of-turn, then the added tokens that are ordinary reply text (tool-call and
    reasoning tags), then the rest."""
    n = len(fam.added)
    iso = pick_glyphs(fam, n + 2)
    sep, fill, b = iso[0], iso[1], iso[2:]
    order = sorted(fam.added, key=lambda t: (t != fam.eos, fam.added_special[t], t))
    a = pick_glyphs(fam, n, isolated=False, exclude=tuple(iso))
    emit = dict(zip(order, b))
    shown = dict(zip(order, a))
    cycle = {}
    for s in fam.added:
        cycle[s], cycle[shown[s]], cycle[emit[s]] = shown[s], emit[s], s
    return Glyphs(cycle, emit, shown, fill, sep)
