"""A small bench for writing one-off checks: the family, the built instruments and a server, in one object.

    lab = Lab("path/to/llama-server")             # uses ./out and the qwen3 family unless told otherwise
    with lab.server("dice") as srv:
        r = srv.completion("x", n_predict=8, seed=1)

The cases under retro/ are written with it.
"""
from __future__ import annotations

import json
import os

from . import laws as L
from .actor import Actor
from .llamacpp import LlamaServer, binary_version
from .tok import fetch_family, load_family


class Lab:
    def __init__(self, llama_server: str, models: str = "out", family: str | None = None, tokenizer: str | None = None, work: str | None = None):
        self.binary = llama_server
        self.models = models
        with open(os.path.join(models, "manifest.json")) as f:
            self.manifest = json.load(f)
        family = family or self.manifest["family"]
        cache = os.environ.get("TESTNZORT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "testnzort")
        self.fam = load_family(tokenizer or fetch_family(family, cache), family)
        self.work = work or os.path.join(models, "work")
        os.makedirs(self.work, exist_ok=True)

    def version(self) -> str:
        return binary_version(self.binary)

    def server(self, kind: str, *, args: tuple = (), slots: int = 2, ctx: int = 4096, jinja: bool = True) -> LlamaServer:
        entry = self.manifest["instruments"][kind]
        return LlamaServer(self.binary, os.path.join(self.models, entry["gguf"]), slots=slots, ctx=ctx, args=args, jinja=jinja,
                           log_path=os.path.join(self.work, f"server-{kind}.log"))

    def actor(self) -> Actor:
        return Actor(self.fam, self.manifest)

    def dice(self) -> tuple[str, list[int], L.Dist]:
        """(face characters, face token ids, the designed distribution)."""
        meta = self.manifest["instruments"]["dice"]["meta"]
        keys = list(meta["faces"])
        base = L.from_logits([meta["logits"][k] for k in keys], meta["floor"], self.fam.vocab - len(keys))
        return meta["face_text"], [int(k) for k in keys], base

    def register(self, kind: str) -> tuple[int, dict]:
        """(period, read-back cycle) of the mirror or the actor."""
        meta = self.manifest["instruments"][kind]["meta"]
        return int(meta["period"]), {int(k): int(v) for k, v in meta["cycle"].items()}
