"""Command line: build the instruments, check them, run them against an engine."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__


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
    sys.exit(0 if selfcheck(_family(args), quick=args.quick) else 1)


def cmd_run(args):
    from .suite import Run, run_all
    fam = _family(args)
    manifest = json.load(open(os.path.join(args.models, "manifest.json")))
    groups = tuple(args.only.split(","))
    run = Run(fam, manifest, args.models, args.llama_server, args.work or os.path.join(args.models, "work"), draws=args.draws,
              server_args=tuple(args.server_arg or ()), jinja=not args.no_jinja)
    receipt = run_all(run, groups)
    known = json.load(open(args.known)) if args.known else {}
    known = {k: v for k, v in known.items() if not k.startswith("_")}
    failed = {r["id"] for r in receipt["results"] if r["verdict"] in ("fail", "error")}
    ran = {r["id"] for r in receipt["results"]}
    unexpected = sorted(failed - set(known))
    healed = sorted(k for k in known if k in ran and k not in failed)
    receipt["known_failures"] = {k: known[k] for k in sorted(failed & set(known))}
    receipt["unexpected_failures"], receipt["no_longer_failing"] = unexpected, healed
    s = receipt["summary"]
    print(f"\n{receipt['engine']['version']}\n{s['pass']} passed, {s['fail']} failed, {s['error']} could not run, {s['info']} for information; {receipt['seconds']} s")
    for k in sorted(failed & set(known)):
        print(f"known failure: {k}: {known[k]}")
    for k in unexpected:
        print(f"UNEXPECTED failure: {k}")
    for k in healed:
        print(f"listed as a known failure but passing now: {k}")
    if args.receipt:
        with open(args.receipt, "w") as f:
            json.dump(receipt, f, indent=1, ensure_ascii=False)
        print(f"receipt: {args.receipt}")
    sys.exit(0 if not unexpected and not healed else 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="testnzort", description="Known-answer test models for LLM inference engines.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q):
        q.add_argument("--family", default="qwen3", help="tokenizer family the instruments carry (default: qwen3)")
        q.add_argument("--tokenizer", help="folder with the family's tokenizer files (default: download the pinned ones)")

    b = sub.add_parser("build", help="build the instruments as GGUF files")
    common(b)
    b.add_argument("--out", default="out")
    b.add_argument("--only", default="dice,mirror,actor")
    b.add_argument("--mirror-period", type=int, default=256)
    b.add_argument("--actor-period", type=int, default=256)
    b.add_argument("--hf", action="store_true", help="also write Hugging Face model folders (safetensors)")
    b.set_defaults(fn=cmd_build)

    c = sub.add_parser("selfcheck", help="check the instruments against their designed functions, with no engine at all")
    common(c)
    c.add_argument("--quick", action="store_true")
    c.set_defaults(fn=cmd_selfcheck)

    r = sub.add_parser("run", help="run the checks against llama.cpp's server")
    common(r)
    r.add_argument("--llama-server", required=True, help="path to the llama-server binary")
    r.add_argument("--models", default="out", help="folder made by `testnzort build`")
    r.add_argument("--only", default="dice,mirror,actor")
    r.add_argument("--draws", type=int, default=10000, help="tokens drawn per sampling law")
    r.add_argument("--receipt", help="write the full result as JSON here")
    r.add_argument("--work", help="folder for server logs")
    r.add_argument("--server-arg", action="append", help="extra argument for llama-server (repeatable)")
    r.add_argument("--no-jinja", action="store_true", help="do not pass --jinja (for builds that predate it)")
    r.add_argument("--known", help="JSON file of failures expected for this build (check id -> reason); the run then fails only on other failures, or when a listed one passes")
    r.set_defaults(fn=cmd_run)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
