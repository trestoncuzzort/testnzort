"""Reference rendering of a chat prompt: the family's own Jinja template, rendered the way Hugging Face does."""
from __future__ import annotations

import json
from datetime import datetime

from .tok import Family


def _env():
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return env


def render(fam: Family, messages: list[dict], *, tools: list | None = None, add_generation_prompt: bool = True, **extra) -> str:
    cfg = fam.config

    def text(key):
        v = cfg.get(key)
        return v.get("content") if isinstance(v, dict) else v

    template = _env().from_string(fam.chat_template)
    return template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                           bos_token=text("bos_token"), eos_token=text("eos_token"), pad_token=text("pad_token"),
                           unk_token=text("unk_token"), **extra)


def render_ids(fam: Family, messages: list[dict], **kw) -> list[int]:
    return fam.encode(render(fam, messages, **kw))
