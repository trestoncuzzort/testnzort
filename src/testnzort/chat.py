"""Reference rendering of a chat prompt: the family's own Jinja template, rendered the way Hugging Face does."""
from __future__ import annotations

import json
from datetime import datetime

from .tok import Family


def _env():
    from jinja2 import nodes
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        """transformers' {% generation %} ... {% endgeneration %}: it marks the assistant's part of a prompt and
        renders its body unchanged."""
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def render(fam: Family, messages: list[dict], *, tools: list | None = None, add_generation_prompt: bool = True, **extra) -> str:
    cfg = fam.config
    special = {}
    for key in ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"):
        v = cfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        if v:                       # transformers passes only the special tokens that are set; an unset one renders as ""
            special[key] = v
    template = _env().from_string(fam.chat_template)
    return template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **{**special, **extra})


def render_ids(fam: Family, messages: list[dict], **kw) -> list[int]:
    return fam.encode(render(fam, messages, **kw))
