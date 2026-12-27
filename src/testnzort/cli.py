"""Command line: build the instruments, check them, run them against an engine."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import KINDS, __version__


def _cache_dir() -> str:
    return os.environ.get("TESTNZORT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "testnzort")


def _family(args):
    from .tok import fetch_family, load_family
    path = args.tokenizer or fetch_family(args.family, _cache_dir())
    return load_family(path, args.family)


def cmd_build(args):
    from .build import build_all
    fam = _family(args)
    m = build_all(fam, args.out, which=tuple(args.only.split(",")), mirror_period=args.mirror_period, actor_period=args.actor_period, hf=args.hf)
    for kind, e in m["instruments"].items():
        print(f"{kind:7} {e['gguf']:24} {e['layers']:4} layers {e['parameters']:>10,} parameters  sha256 {e['gguf_sha256'][:16]}…")
    print(f"manifest: {os.path.join(args.out, 'manifest.json')}")


def cmd_selfcheck(args):
    from .selfcheck import selfcheck
    sys.exit(0 if selfcheck(_family(args), quick=args.quick, only=tuple(args.only.split(",")) if args.only else ()) else 1)


def load_known(path: str | None, family: str = "qwen3") -> dict:
    """Failures expected for a build: check id -> {"why": ..., "observed": text that the failure must show}.

    An entry is written for the Qwen3 family and holds for every other one, unless its "families" says otherwise: the
    text the failure shows with that family's template and tokenizer, or null where that family does not have it."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        entries = {k: v if isinstance(v, dict) else {"why": v} for k, v in json.load(f).items() if not k.startswith("_")}
    out = {}
    for cid, e in entries.items():
        other = e.get("families", {})
        if family not in other:
            out[cid] = e
        elif other[family] is not None:
            out[cid] = {**e, "observed": other[family]}
    return out


def compare_with_known(results: list[dict], known: dict, groups) -> dict:
    """Sort a run's outcome against the list of known failures. Only a failure that looks like the listed one is excused."""
    by_id = {r["id"]: r for r in results}
    out = {"known": [], "unexpected": [], "healed": [], "not_run": []}
    for cid, r in by_id.items():
        if r["verdict"] not in ("fail", "error"):
            continue
        entry = known.get(cid)
        shown = json.dumps([r["observed"], r["note"]], ensure_ascii=False)
        out["known" if entry and r["verdict"] == "fail" and entry.get("observed", "") in shown else "unexpected"].append(cid)
    for cid in known:
        if cid.split(".")[0] in groups and cid not in by_id:
            out["not_run"].append(cid)
        elif cid in by_id and by_id[cid]["verdict"] == "pass":
            out["healed"].append(cid)
    return {k: sorted(v) for k, v in out.items()}


def cmd_run(args):
    from .suite import GROUPS, Run, run_all
    with open(os.path.join(args.models, "manifest.json")) as f:
        manifest = json.load(f)
    if args.family and args.family != manifest["family"]:
        sys.exit(f"the models in {args.models} belong to the family {manifest['family']}, not {args.family}")
    args.family = manifest["family"]
    if bool(args.llama_server) == bool(args.url):
        sys.exit("give either --llama-server or --url")
    groups = tuple(args.only.split(",")) if args.only else tuple(GROUPS)
    if set(groups) - set(GROUPS):
        sys.exit(f"unknown group in --only; the groups are {', '.join(GROUPS)}")
    known = load_known(args.known, args.family)                  # before the run, so that a wrong path costs nothing
    if args.receipt:
        open(args.receipt, "a").close()
    run = Run(_family(args), manifest, args.models, args.llama_server, args.work or os.path.join(args.models, "work"), draws=args.draws,
              server_args=tuple(args.server_arg or ()), jinja=not args.no_jinja, profile=args.engine, url=args.url, model=args.model, width=max(1, args.jobs), weights=args.weights,
              gpu_layers=args.gpu_layers)
    receipt = run_all(run, groups, jobs=args.jobs)
    outcome = compare_with_known(receipt["results"], known, receipt["groups"])
    receipt["outcome"] = {**outcome, "known": {k: known[k]["why"] for k in outcome["known"]}}
    if args.receipt:
        with open(args.receipt, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=1, ensure_ascii=False)
    s = receipt["summary"]
    print(f"\n{receipt['engine'].get('version', receipt['engine']['name'])}\n{s['pass']} passed, {s['fail']} failed, {s['error']} could not run, "
          f"{s['info']} for information; {receipt['seconds']} s")
    for k in outcome["known"]:
        print(f"known failure: {k}: {known[k]['why']}")
    for k in outcome["unexpected"]:
        print(f"UNEXPECTED failure: {k}")
    for k in outcome["healed"]:
        print(f"listed as a known failure but passing now: {k}")
    for k in outcome["not_run"]:
        print(f"listed as a known failure but not run: {k}")
    if args.receipt:
        print(f"receipt: {args.receipt}")
    sys.exit(0 if s["pass"] and not (outcome["unexpected"] or outcome["healed"] or outcome["not_run"]) else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="testnzort", description="Known-answer test models for LLM inference engines.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, default="qwen3"):
        q.add_argument("--family", default=default, help=f"tokenizer family the instruments carry (default: {default or 'the one the models were built for'})")
        q.add_argument("--tokenizer", help="folder with the family's tokenizer files (default: download the pinned ones)")

    b = sub.add_parser("build", help="build the instruments as GGUF files")
    common(b)
    b.add_argument("--out", default="out")
    b.add_argument("--only", default=",".join(KINDS), help="comma-separated: " + ", ".join(KINDS) + " (default: all)")
    b.add_argument("--mirror-period", type=int, default=256)
    b.add_argument("--actor-period", type=int, default=256)
    b.add_argument("--hf", action="store_true", help="also write Hugging Face model folders (safetensors)")
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("selfcheck", help="check the instruments against their designed functions, with no engine at all")
    common(c)
    c.add_argument("--quick", action="store_true", help="leave out the 255-layer mirror")
    c.add_argument("--only", help="comma-separated: dice, walk, mirror, actor, scripts, hybrid, moe, window, adapter")
    c.set_defaults(fn=cmd_selfcheck)

    r = sub.add_parser("run", help="run the checks against an engine")
    common(r, None)
    r.add_argument("--llama-server", help="path to llama.cpp's llama-server; it is started and stopped for each group")
    r.add_argument("--url", help="an engine that already serves ONE of the instruments, e.g. http://127.0.0.1:8000 (use --only to name its groups)")
    r.add_argument("--engine", default="llama.cpp", choices=("llama.cpp", "llama-cpp-python", "ollama", "vllm", "sglang", "mistralrs", "transformers", "other"),
                   help="which engine --url is, for its documented sampler order")
    r.add_argument("--model", help="model name to send with --url (default: the first one the engine lists)")
    r.add_argument("--weights", default="f32", choices=("f32", "f16"), help="precision the engine holds the weights in (default f32)")
    r.add_argument("--jobs", type=int, default=1, help="how many groups, and how many servers for the drawing checks, run at the same time (default 1); the engines never get more threads than there are cores")
    r.add_argument("--models", default="out", help="folder made by `testnzort build`")
    r.add_argument("--only", help="comma-separated groups: dice, draw, walk, mirror, actor, state, hybrid, moe, moedraw, window, adapter, schema, api (default: all)")
    r.add_argument("--draws", type=int, default=10000, help="tokens drawn per sampling law")
    r.add_argument("--receipt", help="write the full result as JSON here")
    r.add_argument("--work", help="folder for server logs")
    r.add_argument("--server-arg", action="append", help="extra argument for llama-server; write --server-arg=--option (repeatable)")
    r.add_argument("--gpu-layers", type=int, default=int(os.environ.get("TESTNZORT_GPU_LAYERS", "0")), metavar="N",
                   help="layers llama-server puts on a graphics card (its -ngl; 999 for all; default 0). A server whose log does not show them there is an error")
    r.add_argument("--no-jinja", action="store_true", help="do not pass --jinja (for builds that predate it)")
    r.add_argument("--known", help="JSON file of failures expected for this build; the run then fails only on other failures, or when a listed one passes")
    r.set_defaults(fn=cmd_run)

    from .selftest import register
    register(sub)

    args = p.parse_args(argv)
    for out in (sys.stdout, sys.stderr):                 # a Windows console or pipe may not know every character
        if hasattr(out, "reconfigure"):
            out.reconfigure(errors="replace")
    args.fn(args)


if __name__ == "__main__":
    main()
