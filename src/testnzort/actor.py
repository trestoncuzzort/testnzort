"""Scripting a reply through an actor model.

An actor emits, as its next token, the read-back of the token that stood `period` tokens before it in the context.
So a client decides the reply by where it writes the script in its own message: the script must start exactly
`period` tokens before the end of the rendered prompt. Everything else is bookkeeping:

  message = SEP + script + STOP + FILL * f

  SEP    a character that tokenizes alone, so the script's first token cannot fuse with the text before it
  script the wanted raw reply, with each special token written as the character that makes the actor emit it
  STOP   the character that makes the actor emit the end-of-turn token
  FILL   padding; f is chosen so that script + STOP + FILL*f + (what the template adds after the message)
         is exactly `period` tokens

How many tokens the template adds after the message is measured, not assumed: one request with a message of
filler only makes the actor read the end of the prompt back.
"""
from __future__ import annotations

import json

from .tok import Family


class ScriptError(ValueError):
    pass


class Actor:
    def __init__(self, fam: Family, manifest: dict):
        meta = manifest["instruments"]["actor"]["meta"]
        g = manifest["glyphs"]
        self.fam, self.period = fam, int(meta["period"])
        self.cycle = {int(k): int(v) for k, v in meta["cycle"].items()}
        self.emit = {int(k): int(v) for k, v in g["emit"].items()}
        self.shown = {int(k): int(v) for k, v in g["shown"].items()}
        self.fill, self.sep = int(g["fill"]), int(g["sep"])
        self.fill_ch, self.sep_ch = fam.decode([self.fill]), fam.decode([self.sep])
        self.stop_ch = fam.decode([self.emit[fam.eos]])
        self.reserved = {fam.decode([t]) for t in list(self.emit.values()) + list(self.shown.values()) + [self.fill, self.sep]}
        self._tail: dict[str, int] = {}

    # ---- script <-> tokens ----
    def translate(self, raw: str) -> str:
        if any(ch in raw for ch in self.reserved):
            raise ScriptError("the script contains a stand-in character")
        out = raw
        for tid in sorted(self.fam.added, key=lambda t: -len(self.fam.added_text[t])):
            out = out.replace(self.fam.added_text[tid], self.fam.decode([self.emit[tid]]))
        return out

    def script_tokens(self, raw: str, stop: bool = True) -> tuple[list[int], list[int]]:
        """(tokens to write into the prompt, tokens the actor will emit for them)."""
        src = self.fam.encode(self.translate(raw) + (self.stop_ch if stop else ""))
        out = [self.cycle.get(t, t) for t in src]
        text = self.fam.decode([t for t in out if not (stop and t == self.fam.eos)])
        if text != raw:
            raise ScriptError(f"script does not survive the round trip: {text!r}")
        return src, out

    def message(self, raw: str, tail: int, stop: bool = True) -> tuple[str, list[int]]:
        """The message content that makes the actor reply `raw`, and the tokens it will emit."""
        src, out = self.script_tokens(raw, stop)
        f = self.period - tail - len(src)
        if f < 0:
            raise ScriptError(f"script of {len(src)} tokens does not fit: period {self.period}, {tail} tokens follow the message")
        body = self.translate(raw) + (self.stop_ch if stop else "") + self.fill_ch * f
        content = self.sep_ch + body
        if self.fam.encode(content) != [self.sep] + src + [self.fill] * f:
            raise ScriptError("the script does not tokenize independently of its surroundings")
        return content, out

    # ---- measuring what follows the message ----
    def probe_content(self) -> str:
        return self.sep_ch + self.fill_ch * (self.period + 40)

    def tail_from_readback(self, text: str) -> int:
        """Given the actor's reply to a filler-only message: how many tokens the template put after the message."""
        text = text.lstrip("\n ")          # white space an engine's parser put in front is judged by the checks, not here
        lead = len(text) - len(text.lstrip(self.fill_ch))
        if lead <= 0 or lead >= self.period:
            raise ScriptError(f"calibration failed: reply starts with {lead} filler characters: {text[:60]!r}")
        return self.period - lead

    def shape_key(self, body: dict) -> str:
        b = json.loads(json.dumps(body))
        b["messages"][-1]["content"] = ""
        for k in ("stream", "max_tokens", "n", "seed", "stop", "logprobs", "top_logprobs", "stream_options", "temperature"):
            b.pop(k, None)
        return json.dumps(b, sort_keys=True)

    def tail(self, chat, body: dict) -> int:
        """`chat` is a function taking a request body and returning the reply's text (content plus reasoning)."""
        key = self.shape_key(body)
        if key not in self._tail:
            probe = json.loads(json.dumps(body))
            probe["messages"][-1]["content"] = self.probe_content()
            for k in ("stop", "n", "stream"):
                probe.pop(k, None)
            probe["max_tokens"] = self.period
            self._tail[key] = self.tail_from_readback(chat(probe))
        return self._tail[key]

    def request(self, chat, body: dict, raw: str, stop: bool = True) -> tuple[dict, list[int]]:
        """A copy of `body` whose last message makes the actor reply `raw`; plus the tokens it will emit."""
        tail = self.tail(chat, body)
        content, out = self.message(raw, tail, stop)
        b = json.loads(json.dumps(body))
        b["messages"][-1]["content"] = content
        b.setdefault("max_tokens", len(out) + 16)
        return b, out
