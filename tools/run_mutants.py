"""Does the suite notice faults? Run its checks through tools/mutant_proxy.py, one planted fault at a time.

    python tools/run_mutants.py --llama-server PATH --out mutants.json [--fault NAME ...] [--shard 1/8]
    python tools/run_mutants.py --merge mutants-*.json --out mutants.json

The engines are started once and shared by all faults. A fault is caught when a check fails with it and the same check
passes without it; the rest of the suite is then not run for that fault. The groups a fault names are run first, then
the others, so a fault is called missed only when every group accepted it. The group `state` starts engines with
arguments of their own and is not part of this test.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutant_proxy import FAULTS, Proxy

from testnzort.lab import Lab
from testnzort.llamacpp import Endpoint
from testnzort.suite import GROUPS, Run

ALL = ("dice", "draw", "walk", "mirror", "actor")
SKIP = ("mirror.raw",)                 # 255 layers; what it checks of a reply is checked on the faster model too


class Caught(BaseException):
    """Raised at the first new failure. Not an Exception, so that no check can swallow it."""


class MutantRun(Run):
    """The suite, talking to a proxy in front of engines that are already running."""

    def __init__(self, lab, bases: dict, work: str, draws: int, excused=frozenset(), only: str | None = None):
        super().__init__(lab.fam, lab.manifest, "", "", work, draws=draws, quiet=True)
        self.bases, self.excused, self.only, self.current = bases, excused, only, None

    def server(self, kind, **kw):
        return Endpoint(self.bases[kind])

    def attempt(self, cid, title, fn):
        if cid not in SKIP and self.only in (None, cid):
            self.current = cid
            super().attempt(cid, title, fn)

    def record(self, cid, title, verdict, **kw):
        super().record(cid, title, verdict, **kw)
        if self.only is None and verdict in ("fail", "error") and cid not in self.excused:
            raise Caught(cid)


def write(path: str, engine: str, excused: dict, rows: list):
    with open(path, "w") as f:
        json.dump({"engine": engine, "failing_without_fault": excused, "caught": sum(r["result"] == "caught" for r in rows),
                   "missed": sum(r["result"] == "missed" for r in rows), "broken": sum(r["result"] == "broken" for r in rows), "faults": rows}, f, indent=1, ensure_ascii=False)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llama-server")
    p.add_argument("--models", default="out")
    p.add_argument("--out", required=True, help="write the table here")
    p.add_argument("--work", default="out/work-mutants", help="folder for server logs")
    p.add_argument("--fault", action="append", help="run only this fault (repeatable)")
    p.add_argument("--shard", default="1/1", help="i/n: run every n-th fault, starting at the i-th")
    p.add_argument("--merge", nargs="+", help="join the tables of several shards")
    a = p.parse_args()
    order = {f.name: i for i, f in enumerate(FAULTS)}
    if a.merge:
        parts = []
        for x in a.merge:
            with open(x) as f:
                parts.append(json.load(f))
        rows = sorted({r["fault"]: r for x in parts for r in x["faults"]}.values(), key=lambda r: order[r["fault"]])
        write(a.out, parts[0]["engine"], {k: v for x in parts for k, v in x["failing_without_fault"].items()}, rows)
        print(f"{len(rows)} faults: {sum(r['result'] == 'caught' for r in rows)} caught, missed: {[r['fault'] for r in rows if r['result'] == 'missed']}, broken: {[r['fault'] for r in rows if r['result'] == 'broken']}")
        return
    i, n = (int(x) for x in a.shard.split("/"))
    todo = [f for f in FAULTS if not a.fault or f.name in a.fault][i - 1::n]
    lab = Lab(a.llama_server, models=a.models, work=os.path.join(a.work, str(i)))
    servers = {k: lab.server(k, slots=4) for k in ("dice", "walk", "actor")}
    proxies, rows = {}, []
    broken: list[str] = []                            # hooks of the present fault that raised
    excused: dict[str, str] = {}                      # checks that fail without any fault too

    def run_group(group, fault, draws, only=None):
        """(the id of the first new failure or None, the check it belongs to, all results, messages seen, changed)"""
        for x in proxies.values():
            x.set(fault)
        run, hit = MutantRun(lab, {k: x.base for k, x in proxies.items()}, lab.work, draws, frozenset(excused), only), None
        try:
            GROUPS[group](run)
        except Caught as e:
            hit = str(e)
        if fault:
            broken.extend(x.broken for x in proxies.values() if x.broken)
        return hit, run.current, {r["id"]: r for r in run.results}, sum(x.seen for x in proxies.values()), sum(x.changed for x in proxies.values())

    try:
        for k, s in servers.items():
            s.__enter__()
            proxies[k] = Proxy(s.base)
        for f in todo:
            t0 = time.time()
            broken.clear()
            row = {"fault": f.name, "area": f.area, "what": f.what, "result": "missed", "caught_by": None, "note": None,
                   "messages_changed": {}, "draws_per_law": f.draws}
            for group in list(f.groups) + [g for g in ALL if g not in f.groups]:
                draws = f.draws if group in ("draw", "walk") else 2000
                while True:
                    hit, check, got, seen, changed = run_group(group, f, draws)
                    if hit is None:
                        break
                    clean = run_group(group, None, draws, only=check)[2].get(hit, {"verdict": "absent"})
                    if clean["verdict"] in ("pass", "absent"):
                        break
                    excused[hit] = clean["note"]              # it fails anyway: look past it
                row["messages_changed"][group] = f"{changed} of {seen}"
                if broken:                                    # the proxy failed to plant the fault: neither caught nor missed
                    row.update(result="broken", note=broken[0])
                    break
                if hit:
                    row.update(result="caught", caught_by=hit, note=got[hit]["note"][:200])
                    break
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f"{row['result']:7} {f.name:34} {row['seconds']:6} s  {row['caught_by'] or row['messages_changed']}", flush=True)
            write(a.out, lab.version(), excused, rows)
    finally:
        for k, s in servers.items():
            if k in proxies:
                proxies[k].close()
            s.__exit__()


if __name__ == "__main__":
    main()
