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

from tokenizers import AddedToken, Tokenizer

# A family is one JSON file in the `families` folder beside this module:
#   source        URL prefix the tokenizer files are fetched from (the model publisher, at a pinned revision)
#   files         file name -> sha256; every file is checked after download
#   gguf_pre      the name llama.cpp uses for this tokenizer's pre-tokenizer
#   license       licence of the tokenizer files
#   turn_ends     (optional) further tokens that end the assistant's turn, beside the tokenizer's eos_token
#   strict_replies (optional) true when text outside the reply format is an error, so that a model that only reads its
#                 prompt back cannot be used through a chat endpoint
#   chat_template (optional) {"source": URL, "sha256": ..., "license": ...} of a template that replaces the
#                 tokenizer's own, for model families that share a vocabulary and differ in their reply format
_FAMILY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "families")


def family_spec(name: str) -> dict:
    path = os.path.join(_FAMILY_DIR, name + ".json")
    if not os.path.exists(path):
        known = sorted(f[:-5] for f in os.listdir(_FAMILY_DIR) if f.endswith(".json"))
        raise ValueError(f"unknown family {name!r}; known: {', '.join(known)}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Stand-in characters. Tokenizers in the GPT-2 family split every numeric character off on its own before merging,
# so numeric characters cannot fuse with their neighbours; they are tried first. Rare capital letters and symbols
# follow, and last the Chinese characters that are one token, rarest (highest token id) first, for families with
# hundreds of added tokens. pick_glyphs() checks each candidate against the tokenizer at hand.
_LETTER_BLOCKS = [(0x0531, 0x0557), (0x10A0, 0x10C6), (0x0391, 0x03AA), (0x0410, 0x0430), (0x05D0, 0x05EB), (0x13A0, 0x13F5)]
_NEIGHBOURS = [("", ""), ("a", "b"), (" ", " "), ("1", "2"), ("\n", "\n"), (".", ","), ("{\"", "\":"), ("x ", " y"), ("A", "Z")]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


FAMILY_TEMPLATE = "family_template.jinja"


def fetch_family(name: str, cache_dir: str) -> str:
    """Download a family's tokenizer files (once) and verify them. Returns the folder."""
    spec = family_spec(name)
    out = os.path.join(cache_dir, "tokenizers", name)
    os.makedirs(out, exist_ok=True)
    wanted = [(fname, spec["source"] + fname, digest) for fname, digest in spec["files"].items()]
    if spec.get("chat_template"):
        wanted.append((FAMILY_TEMPLATE, spec["chat_template"]["source"], spec["chat_template"]["sha256"]))
    for fname, url, digest in wanted:
        path = os.path.join(out, fname)
        if not os.path.exists(path):
            req = urllib.request.Request(url, headers={"User-Agent": "known-answer-test-client"})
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
    turn_ends: tuple = ()
    strict_replies: bool = False

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def ids(self) -> dict:
        """Token ids for a model config. A family without a BOS token gets its pad token there, as its real models do."""
        return {"bos": self.pad if self.bos is None else self.bos, "eos": self.eos, "pad": self.pad}

    def special_ids(self) -> dict:
        """GGUF special-token fields that the tokenizer config names, beyond bos, eos and pad."""
        out = {}
        for key, field_name in (("unk_token", "unknown"), ("sep_token", "seperator"), ("cls_token", "cls"), ("mask_token", "mask")):
            v = self.config.get(key)
            v = v.get("content") if isinstance(v, dict) else v
            if v and self.tok.token_to_id(v) is not None:
                out[field_name] = self.tok.token_to_id(v)
        return out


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
    # Tokens that only tokenizer_config.json lists. Hugging Face adds them when it loads the tokenizer, and llama.cpp's
    # converter counts them, so the vocabulary is short without them (Qwen3.5 has seven such tokens).
    known = {int(a["id"]) for a in added}
    for key, v in sorted((cfg.get("added_tokens_decoder") or {}).items(), key=lambda kv: int(kv[0])):
        if int(key) in known:
            continue
        special = bool(v.get("special"))
        token = AddedToken(v["content"], single_word=bool(v.get("single_word")), lstrip=bool(v.get("lstrip")),
                           rstrip=bool(v.get("rstrip")), normalized=bool(v.get("normalized")), special=special)
        (tok.add_special_tokens if special else tok.add_tokens)([token])
        if tok.token_to_id(v["content"]) != int(key):
            raise ValueError(f"added token {v['content']!r} got id {tok.token_to_id(v['content'])}, the tokenizer config says {key}")
        added.append({"id": int(key), "content": v["content"], "special": special})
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
    spec = family_spec(name) if os.path.exists(os.path.join(_FAMILY_DIR, name + ".json")) else {}
    if spec.get("chat_template"):
        with open(os.path.join(path, FAMILY_TEMPLATE), encoding="utf-8") as f:
            template = f.read()
    return Family(
        name=name, path=path, tok=tok, vocab=tok.get_vocab_size(with_added_tokens=True),
        added=[int(a["id"]) for a in added], added_text={int(a["id"]): a["content"] for a in added},
        added_special={int(a["id"]): bool(a.get("special")) for a in added},
        bos=bos, eos=eos, pad=pad if pad is not None else eos, eos_text=eos_text, chat_template=template or "",
        gguf_pre=spec.get("gguf_pre", "default"), config=cfg, raw=raw,
        turn_ends=(eos_text, *spec.get("turn_ends", ())), strict_replies=bool(spec.get("strict_replies")))


_SYMBOL_BLOCKS = [(0x2200, 0x2300), (0x2500, 0x2580), (0x25A0, 0x2600), (0x2600, 0x2700)]   # rare symbols, as a last resort


def _candidates(fam: Family):
    for cp in range(0x80, 0x10000):
        if unicodedata.category(chr(cp)).startswith("N"):
            yield chr(cp)
    for lo, hi in _LETTER_BLOCKS + _SYMBOL_BLOCKS:
        for cp in range(lo, hi):
            yield chr(cp)
    single = []
    for cp in range(0x4E00, 0xA000):
        ids = fam.encode(chr(cp))
        if len(ids) == 1:
            single.append((-ids[0], chr(cp)))
    for _, ch in sorted(single):
        yield ch


def pick_glyphs(fam: Family, count: int, *, isolated: bool = True, exclude: tuple = ()) -> list[int]:
    """`count` token ids of single characters to serve as stand-ins.

    isolated=True keeps only characters that tokenize alone next to a set of typical neighbours and next to
    themselves; that is needed for stand-ins a client writes into a prompt. Stand-ins the model only emits do not
    need it.
    """
    out, banned = [], set(fam.added) | set(exclude)
    for ch in _candidates(fam):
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
