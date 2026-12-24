"""Run known-bug cases on the build before the fix and on the build after it.

usage: python tools/retro.py retro/SLUG [retro/SLUG ...] [--jobs 4]

A case is a folder with
  case.json   {"title", "engine", "issue", "fix", "fix_commit", "before", "after", "instrument", "family"?}
  case.py     def check(lab) -> {"ok": bool, "expected": ..., "observed": ...}
`before` and `after` are llama.cpp release tags; both builds are downloaded with tools/get-llama.sh. The models are
built into out/ (family qwen3) or out-FAMILY/ when they are not there yet.

The case HOLDS when check() returns ok = False on `before` and ok = True on `after`. A check that raises, because the
server did not start or a control inside the case went wrong, has shown nothing: that side is "could not run", and the
case does not hold. The outcome is written to result.json.
"""
import argparse
import concurrent.futures as cf
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def binary(tag: str) -> str:
    p = subprocess.run(["bash", os.path.join(HERE, "get-llama.sh"), tag], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr.strip()[-300:])
    return p.stdout.strip().splitlines()[-1]


def models_for(family: str) -> str:
    out = "out" if family == "qwen3" else "out-" + family
    if not os.path.exists(os.path.join(out, "manifest.json")):
        subprocess.run([sys.executable, "-m", "testnzort.cli", "build", "--family", family, "--out", out], check=True, stdout=subprocess.DEVNULL)
    return out


def run_side(case: str, meta: dict, side: str) -> dict:
    from testnzort.lab import Lab
    tag, family = meta[side], meta.get("family", "qwen3")
    slug = os.path.basename(os.path.normpath(case))
    spec = importlib.util.spec_from_file_location("case_" + slug.replace("-", "_"), os.path.join(case, "case.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lab = None
    try:
        lab = Lab(binary(tag), models=models_for(family), family=family, work=os.path.join(models_for(family), "work", f"{slug}-{side}"))
        out = mod.check(lab)
        out["outcome"] = "right" if out["ok"] else "wrong"
    except Exception as e:  # noqa: BLE001
        out = {"ok": False, "outcome": "could not run", "expected": None, "observed": f"{type(e).__name__}: {e}"[:400]}
    return {"tag": tag, "build": lab.version() if lab else None, **out}


def run_case(case: str) -> dict:
    with open(os.path.join(case, "case.json")) as f:
        meta = json.load(f)
    result = {"case": os.path.basename(os.path.normpath(case)), **{k: meta[k] for k in ("title", "issue", "fix")}}
    for side in ("before", "after"):
        result[side] = run_side(case, meta, side)
    result["holds"] = result["before"]["outcome"] == "wrong" and result["after"]["outcome"] == "right"
    with open(os.path.join(case, "result.json"), "w") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="+")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    cases = [c for c in args.cases if os.path.exists(os.path.join(c, "case.json"))]
    for c in cases:                               # one at a time, so that two cases do not build the same models at once
        with open(os.path.join(c, "case.json")) as f:
            models_for(json.load(f).get("family", "qwen3"))
    held = 0
    with cf.ProcessPoolExecutor(args.jobs) as ex:
        for r in ex.map(run_case, cases):
            held += r["holds"]
            print(f"{'HOLDS' if r['holds'] else 'DOES NOT HOLD':14} {r['case']}")
            for side in ("before", "after"):
                x = r[side]
                print(f"    {side:6} {x['tag']:7} {x['outcome']:13} observed: {json.dumps(x['observed'], ensure_ascii=False)[:170]}")
    print(f"{held} of {len(cases)} cases hold")
    sys.exit(0 if held == len(cases) else 1)


if __name__ == "__main__":
    main()
