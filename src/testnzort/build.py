"""Build the instruments for a tokenizer family and write them out with a manifest."""
from __future__ import annotations

import json
import os

from . import KINDS, __version__
from . import hybrid as H
from . import instruments as I
from . import moe
from .ggufio import write_gguf
from .tok import Family, _sha256, make_glyphs
from .window import build_window, write_gguf as write_window_gguf

DICE_FACES = "0123456789"
DICE_PROBS = [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]


def dice_faces(fam: Family) -> dict[int, float]:
    ids = []
    for ch in DICE_FACES:
        e = fam.encode(ch)
        if len(e) != 1:
            raise ValueError(f"{ch!r} is not a single token in this tokenizer")
        ids.append(e[0])
    if len(set(ids)) != len(ids) or any(fam.decode([i]) != ch for i, ch in zip(ids, DICE_FACES)):
        raise ValueError("the digits are not ten distinct single tokens in this tokenizer")
    return dict(zip(ids, DICE_PROBS))


def build_all(fam: Family, out_dir: str, *, which=KINDS, mirror_period: int = 256,
              actor_period: int = 256, hf: bool = False) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    glyphs = make_glyphs(fam)
    manifest = {"testnzort": __version__, "family": fam.name, "vocab": fam.vocab, "eos": fam.eos,
                "glyphs": glyphs.to_json(), "instruments": {}}
    for kind in which:
        if kind == "dice":
            inst = I.build_dice(fam.vocab, dice_faces(fam), **fam.ids())
            extra = {"face_text": DICE_FACES}
        elif kind == "walk":
            inst = I.build_walk(fam.vocab, dice_faces(fam), **fam.ids())
            extra = {"face_text": DICE_FACES}
        elif kind == "mirror":
            inst = I.build_mirror(fam.vocab, glyphs.cycle, period=mirror_period, **fam.ids())
            extra = {"glyphs": glyphs.to_json()}
        elif kind == "actor":
            inst = I.build_actor(fam.vocab, glyphs.cycle, period=actor_period, **fam.ids())
            extra = {"glyphs": glyphs.to_json()}
        elif kind == "hybrid":
            inst = H.build_hybrid(fam.vocab, glyphs.cycle, blank=H.pick_blank(fam, glyphs), **fam.ids())
            extra = {"glyphs": glyphs.to_json()}
        elif kind == "moe":
            inst = moe.build_moe(fam.vocab, dice_faces(fam), **fam.ids())
            extra = {"face_text": DICE_FACES}
        elif kind == "window":
            inst = build_window(fam.vocab, glyphs.cycle, **fam.ids())
            extra = {"glyphs": glyphs.to_json()}
        else:
            raise ValueError(kind)
        name = f"{kind}-{fam.name}"
        path = os.path.join(out_dir, name + ".gguf")
        {"hybrid": H.write_gguf, "window": write_window_gguf}.get(kind, write_gguf)(inst, fam, path, name, extra)
        entry = {"kind": kind, "gguf": os.path.basename(path), "gguf_sha256": _sha256(path),
                 "weights_sha256": inst.digest(), "layers": inst.config["num_hidden_layers"],
                 "parameters": int(sum(a.size for a in inst.tensors.values())), "meta": {**inst.meta, **extra}}
        if hf:
            entry["hf_dir"] = name + "-hf"
            I.save(inst, os.path.join(out_dir, name + "-hf"), fam.path, extra, fam.chat_template)
        manifest["instruments"][kind] = entry
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest
