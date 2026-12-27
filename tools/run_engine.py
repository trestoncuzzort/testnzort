#!/usr/bin/env python3
"""Serve one family's instruments with an engine other than llama.cpp, run the checks that engine can take, stop it.

    python tools/run_engine.py mistralrs --binary PATH --models out-qwen3 --out results

The models folder is made by `testnzort build --hf`. For each instrument the engine is started, the checks run, and a
receipt `ENGINE.FAMILY.PART.json` is written to --out beside the engine's log. A failed check does not make this script
fail: the receipts are the result. It fails when a receipt could not be made at all.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

# instrument -> the groups that run on it. Of `window` these are the two chat checks; the hybrid, the experts and the
# adapters are checked with prompts of token ids or options of llama-server, which these engines do not take.
PARTS = {"dice": "dice,draw", "actor": "mirror,actor", "window": "window"}
# what is asked of an engine, where that is not everything: mistral.rs 0.9.5 has no OLMo architecture, which is the window's
ONLY = {"vllm": ("dice",), "mistralrs": ("dice", "actor")}


def port_of(engine: str, kind: str) -> int:           # a port for each part, so that they can run at the same time
    return {"ollama": 11500, "llama-cpp-python": 8101, "mistralrs": 8102, "vllm": 8103}[engine] + 20 * list(PARTS).index(kind)


def command(engine: str, binary: str, kind: str, gguf: str, hf: str, threads: int) -> tuple[list[str], dict]:
    """(command line, extra environment) that serves one instrument. Every option that is not a path, a port or a size is
    explained here, because it decides what the results mean."""
    port = str(port_of(engine, kind))
    if engine == "ollama":                       # the models are added afterwards, over its own API
        return [binary, "serve"], {"OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_CONTEXT_LENGTH": "4096", "OLLAMA_NUM_PARALLEL": "1",
                                    "OLLAMA_MODELS": os.path.join(os.path.dirname(gguf), "ollama-" + kind)}
    if engine == "llama-cpp-python":
        # Probabilities need logits_all, which makes this server keep and sort the logits of every token: minutes for each
        # request of the prompt checks. So only the dice gets it; the prompt checks then run without probabilities.
        return [binary, "-m", "llama_cpp.server", "--model", gguf, "--port", port, "--n_ctx", "4096", "--n_threads", str(threads),
                "--logits_all", "true" if kind == "dice" else "false"], {}
    if engine == "mistralrs":                    # the Hugging Face folder: the publisher's own tokenizer and template files
        return [binary, "serve", "--cpu", "-p", port, "-m", hf, "--dtype", "f32"], {"RAYON_NUM_THREADS": str(threads), "HF_HUB_OFFLINE": "1"}
    if engine == "vllm":
        # its CPU page asks for Intel's OpenMP library to be loaded first; the wheel brings it along
        omp = next(iter(glob.glob(os.path.join(os.path.dirname(os.path.dirname(binary)), "**", "libiomp5.so"), recursive=True)), "")
        return [binary, "serve", hf, "--port", port, "--dtype", "float32", "--max-model-len", "4096", "--max-logprobs", "20",
                "--kv-cache-memory-bytes", str(1 << 29), "--enforce-eager"], {"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "LD_PRELOAD": omp}
    raise ValueError(engine)


def tail(path: str, lines: int = 40) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(f.readlines()[-lines:])


def wait_until_up(url: str, proc, seconds: float) -> bool:
    end = time.monotonic() + seconds
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < end and proc.poll() is None:
        try:
            with opener.open(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except OSError:
            time.sleep(0.5)
    return False


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(20)


def run_part(a, manifest: dict, kind: str) -> bool:
    engine, family = a.engine, manifest["family"]
    entry = manifest["instruments"][kind]
    name = f"{engine}.{family}.{kind}"
    gguf, hf = (os.path.abspath(os.path.join(a.models, entry[k])) for k in ("gguf", "hf_dir"))
    variant = None
    if engine == "vllm":                         # its CPU kernels do not take the dice's head size; same function, wider
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
        from testnzort.cli import _cache_dir
        from testnzort.tok import fetch_family, load_family
        from testnzort.variants import save_wide_dice
        hf += "-wide"
        variant = {"head_size": 32, "weights_sha256": save_wide_dice(load_family(fetch_family(family, _cache_dir()), family), hf)}
    cmd, env = command(engine, a.binary, kind, gguf, hf, a.threads)
    base, log_path = f"http://127.0.0.1:{port_of(engine, kind)}", os.path.join(a.out, name + ".server.log")
    model = []
    print(f"=== {name}: {' '.join(cmd)}", flush=True)
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **env}, start_new_session=True)
        try:
            t0 = time.monotonic()
            if not wait_until_up(base + ("/api/version" if engine == "ollama" else "/v1/models"), proc, a.startup):
                print(f"{name}: the server did not come up in {time.monotonic() - t0:.0f} s\n{tail(log_path)}", flush=True)
                return False
            if engine == "ollama":
                modelfile = os.path.join(a.out, name + ".Modelfile")
                with open(modelfile, "w") as f:
                    f.write(f"FROM {gguf}\n")
                model = ["--model", f"tz-{kind}"]
                subprocess.run([a.binary, "create", model[1], "-f", modelfile], env={**os.environ, **env}, check=True, stdout=log, stderr=log)
            print(f"{name}: up after {time.monotonic() - t0:.0f} s", flush=True)
            receipt = os.path.join(a.out, name + ".json")
            done = subprocess.run([sys.executable, "-m", "testnzort.cli", "run", "--url", base, "--engine", engine, *model, "--models", a.models,
                                   "--only", a.only or PARTS[kind], "--draws", str(a.draws), "--work", os.path.join(a.out, "work"), "--receipt", receipt],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=a.limit)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            print(f"{name}: {type(e).__name__}: {str(e)[:300]}\n{tail(log_path)}", flush=True)
            return False
        finally:
            stop(proc)
    with open(os.path.join(a.out, name + ".txt"), "w") as f:
        f.write(done.stdout)
    print("\n".join(ln[:300] for ln in done.stdout.splitlines() if ln.strip() and not ln.startswith(("  PASS", "UNEXPECTED", "receipt"))), flush=True)
    if not os.path.getsize(receipt):
        return False
    with open(receipt, encoding="utf-8") as f:
        r = json.load(f)
    r["engine"] |= {"version": a.version, "command": [c.replace(os.path.abspath(a.models), a.models) for c in cmd]} | ({"variant": variant} if variant else {})
    with open(receipt, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1, ensure_ascii=False)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("engine", choices=("ollama", "llama-cpp-python", "mistralrs", "vllm"))
    p.add_argument("--binary", required=True, help="the engine's program; for llama-cpp-python the Python that has it")
    p.add_argument("--version", default="", help="written into the receipt")
    p.add_argument("--models", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--part", choices=tuple(PARTS), help="only this instrument")
    p.add_argument("--only", help="only these groups (with --part)")
    p.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--startup", type=float, default=300, help="seconds the server may take to come up")
    p.add_argument("--limit", type=float, default=1500, help="seconds one part may take")
    a = p.parse_args()
    a.binary = a.binary if os.sep not in a.binary else os.path.abspath(a.binary)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.models, "manifest.json")) as f:
        manifest = json.load(f)
    kinds = [k for k in ONLY.get(a.engine, tuple(PARTS)) if a.part in (None, k)]
    if not kinds:
        print(f"{a.engine}: the {a.part} is not asked of this engine")
    sys.exit(0 if all([run_part(a, manifest, k) for k in kinds]) else 1)


if __name__ == "__main__":
    main()
