"""What llama.cpp's log says about a graphics card: which device it uses and how many layers it really put there.

The lines are written by `load_tensors` and `llama_prepare_model_devices` in llama.cpp's src/. They are of level "info" there, which the
server shows only from log verbosity 4 on, so a server that is asked for layers on the card is started with `VERBOSE`."""
from __future__ import annotations

import re

VERBOSE = ("-lv", "4")

_DEVICE = re.compile(r"using device (\S+) \((.*?)\) \((.*?)\) - (\d+) MiB free")
_LAYERS = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_BUFFER = re.compile(r"(\S+)\s+(model|KV|RS|LoRA|compute) buffer size\s*=\s*([\d.]+) MiB")


def read_log(text: str) -> dict:
    """{"devices": [...], "layers": [[on the card, of], ...], "buffers_mib": {...}}; one entry in `layers` per model the server loaded."""
    devices = []
    for name, what, bus, _ in _DEVICE.findall(text):
        d = {"backend": re.sub(r"\d+$", "", name), "device": name, "description": what, "id": bus}
        if d not in devices:
            devices.append(d)
    buffers = {}
    for name, kind, size in _BUFFER.findall(text):
        buffers[f"{name} {kind}"] = max(buffers.get(f"{name} {kind}", 0.0), float(size))
    return {"devices": devices, "layers": [[int(a), int(b)] for a, b in _LAYERS.findall(text)], "buffers_mib": buffers}


def faults(seen: dict, asked: int, models: int = 1) -> list[str]:
    """Why a server that was asked for `asked` layers on the card did not put them there. `models` is how many models it loads: two with a
    draft model. A run that stayed on the CPU, or half of it, must not count as one on the card."""
    if asked == 0:
        return []
    if not seen["devices"]:
        return ["the server's log names no graphics card"]
    if not seen["layers"]:
        return ["the server's log does not say that layers were offloaded"]
    if len(seen["layers"]) < models:
        return [f"the server's log speaks of {len(seen['layers'])} model(s) on the card, but it loads {models}"]
    return [f"only {on} of {total} layers are on the card, {asked} were asked for" for on, total in seen["layers"] if on < min(asked, total)]
