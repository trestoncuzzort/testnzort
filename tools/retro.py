"""Run one known-bug case on the build before the fix and on the build after it.

usage: python tools/retro.py retro/SLUG [--models out]

A case is a folder with
  case.json   {"title", "engine", "issue", "fix", "fix_commit", "before", "after", "instrument", "family"?}
  case.py     def check(lab) -> {"ok": bool, "expected": ..., "observed": ...}
`before` and `after` are llama.cpp release tags; both builds are downloaded with tools/get-llama.sh.
The case holds when check() is not ok on `before` and ok on `after`. The outcome is written to result.json.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def binary(tag: str) -> str:
    out = subprocess.run(["bash", os.path.join(HERE, "get-llama.sh"), tag], capture_output=True, text=True, check=True).stdout.strip()
    return out.splitlines()[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--models", default=None)
    args = ap.parse_args()
    from testnzort.lab import Lab

    with open(os.path.join(args.case, "case.json")) as f:
        meta = json.load(f)
    spec = importlib.util.spec_from_file_location("case", os.path.join(args.case, "case.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    models = args.models or meta.get("models", "out")
    result = {"case": os.path.basename(os.path.normpath(args.case)), **{k: meta[k] for k in ("title", "issue", "fix", "before", "after")}}
    for side in ("before", "after"):
        lab = Lab(binary(meta[side]), models=models, family=meta.get("family"), work=os.path.join(models, f"work-{meta[side]}"))
        try:
            out = mod.check(lab)
        except Exception as e:  # noqa: BLE001  a crash or an HTTP error is an observation too
            out = {"ok": False, "expected": None, "observed": f"{type(e).__name__}: {e}"[:400]}
        result[side + "_build"] = lab.version()
        result[side] = {"tag": meta[side], **out}
        print(f"{side:6} {meta[side]:7} {'ok' if out['ok'] else 'NOT ok'}  observed: {json.dumps(out['observed'], ensure_ascii=False)[:200]}")
    result["holds"] = (not result["before"]["ok"]) and result["after"]["ok"]
    with open(os.path.join(args.case, "result.json"), "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print("HOLDS: fails before the fix, passes after it" if result["holds"] else "DOES NOT HOLD")
    sys.exit(0 if result["holds"] else 1)


main()
