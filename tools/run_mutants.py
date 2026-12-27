"""Does the suite notice faults? Run its checks through tools/mutant_proxy.py, one planted fault at a time.

    python tools/run_mutants.py --llama-server PATH --out mutants.json [--fault NAME ...] [--shard 1/8]
    python tools/run_mutants.py --merge mutants-*.json --out mutants.json

The engines for the dice, the walk and the actor are started once and shared by all faults; a check that needs an engine
with arguments of its own, or another instrument, gets one with a proxy in front. A fault is caught when a check fails
with it and the same check passes without it; the rest of the suite is then not run for that fault. The groups a fault
names are run first, then the others, so a fault is called missed only when every group accepted it. The two checks on
the 255-layer mirror are not part of this test.

With --known FILE the listed failures of the build are looked past from the start. Any other check that fails on an engine
nothing was done to ends the run with exit code 1: either the suite calls a healthy engine wrong, or the list lacks a
failure. That is so when the check fails again without the fault, and also when the fault had changed no message of its group,
whatever the second run says. Both notes are printed and kept in the table, under "unlisted".
Without --known each failure of the build is found again in this way and looked past, and its group then starts over; both
notes are kept here too. --merge ends with exit code 1 when a part has an unlisted failure or a fault was not run.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mutant_proxy import FAULTS, Proxy

from testnzort.cli import load_known
from testnzort.lab import Lab
from testnzort.llamacpp import Endpoint
from testnzort.suite import GROUPS, Run

ALL = tuple(GROUPS)
SKIP = ("mirror.raw", "state.context-shift")       # 255 layers; what they check of a reply is checked on the faster models too


class Caught(BaseException):
    """Raised at the first new failure. Not an Exception, so that no check can swallow it."""


class MutantRun(Run):
    """The suite, talking to a proxy in front of engines that are already running."""

    def __init__(self, lab, shared: dict, fault, work: str, draws: int, excused=frozenset(), only: str | None = None):
        super().__init__(lab.fam, lab.manifest, lab.models, lab.binary, work, draws=draws, quiet=True)
        self.shared, self.fault, self.excused, self.only = shared, fault, excused, only
        self.proxies = list(shared.values())
        self.where = {"depth": 0, "check": None, "hit": None}      # shared with the copies of this run that a group makes

    @contextlib.contextmanager
    def server(self, kind, *, args=(), tag="", **kw):
        change = self.fault.arguments if self.fault and self.fault.planted_on(kind) else None
        if kind in self.shared and not args and not change:
            yield Endpoint(self.shared[kind].base)
            return
        wanted = tuple(args)
        args = tuple(change(wanted)) if change else wanted
        with super().server(kind, args=args, tag=tag, **kw) as srv:
            proxy = Proxy(srv.base, kind)
            proxy.set(self.fault)
            proxy.changed += args != wanted
            self.proxies.append(proxy)
            try:
                yield Endpoint(proxy.base)
            finally:
                proxy.close()

    def attempt(self, cid, title, fn):
        """A check that makes further attempts (one server, several checks) is run again as a whole, so it is the outermost
        one that counts."""
        if self.where["hit"] or cid in SKIP or not self.where["depth"] and self.only not in (None, cid):
            return                                         # after a hit: a pool may start one more check before it stops
        if not self.where["depth"]:
            self.where["check"] = cid
        self.where["depth"] += 1
        try:
            Run.attempt(self, cid, title, fn)              # not super(): a group may call this with a copy of the run
        finally:
            self.where["depth"] -= 1

    def record(self, cid, title, verdict, **kw):
        super().record(cid, title, verdict, **kw)
        if self.only is None and verdict in ("fail", "error") and cid not in self.excused:
            self.where["hit"] = self.where["hit"] or (cid, self.where["check"])
            raise Caught(cid)


def write(path: str, engine: str, excused: dict, rows: list, unlisted: list = ()):
    with open(path, "w") as f:
        json.dump({"engine": engine, "failing_without_fault": excused, **({"unlisted": list(unlisted)} if unlisted else {}), "caught": sum(r["result"] == "caught" for r in rows),
                   "missed": sum(r["result"] == "missed" for r in rows), "broken": sum(r["result"] == "broken" for r in rows), "faults": rows}, f, indent=1, ensure_ascii=False)
        f.write("\n")


def said(u: dict) -> str:
    return (f"{u['check']} fails on an engine nothing was done to, and is not in the list of known failures (met with {u['fault']}, "
            f"which had changed {u['messages_changed']} messages of the group)\n  first:            {u['first']}\n  without the fault: {u['again']}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llama-server")
    p.add_argument("--models", default="out")
    p.add_argument("--out", required=True, help="write the table here")
    p.add_argument("--work", default="out/work-mutants", help="folder for server logs")
    p.add_argument("--fault", action="append", help="run only this fault (repeatable)")
    p.add_argument("--known", help="list of the failures this build is known for, such as known/llama.cpp-b13642.json")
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
        unlisted = [u for x in parts for u in x.get("unlisted", [])]
        write(a.out, parts[0]["engine"], {k: v for x in parts for k, v in x["failing_without_fault"].items()}, rows, unlisted)
        print(f"{len(rows)} faults: {sum(r['result'] == 'caught' for r in rows)} caught, missed: {[r['fault'] for r in rows if r['result'] == 'missed']}, broken: {[r['fault'] for r in rows if r['result'] == 'broken']}")
        left = [f for f in order if f not in {r["fault"] for r in rows}]
        if left:
            print(f"not run: {left}")
        for u in unlisted:
            print(said(u))
        if left or any(u["stopped"] for u in unlisted):
            sys.exit(1)
        return
    i, n = (int(x) for x in a.shard.split("/"))
    todo = [f for f in FAULTS if not a.fault or f.name in a.fault][i - 1::n]
    lab = Lab(a.llama_server, models=a.models, work=os.path.join(a.work, str(i)))
    servers = {k: lab.server(k, slots=4) for k in ("dice", "walk", "actor")}
    proxies, rows, unlisted = {}, [], []
    broken: list[str] = []                            # hooks of the present fault that raised
    excused = {k: e["why"] for k, e in load_known(a.known, lab.fam.name).items()}      # checks that fail without any fault too

    def run_group(group, fault, draws, only=None):
        """((the id of the first new failure, the check it belongs to) or None, all results, messages seen, changed)"""
        for x in proxies.values():
            x.set(fault)
        run = MutantRun(lab, proxies, fault, lab.work, draws, frozenset(excused), only)
        try:
            GROUPS[group](run)
        except Caught:
            pass
        if fault:
            broken.extend(x.broken for x in run.proxies if x.broken)
        return run.where["hit"], {r["id"]: r for r in run.results}, sum(x.seen for x in run.proxies), sum(x.changed for x in run.proxies)

    try:
        for k, s in servers.items():
            s.__enter__()
            proxies[k] = Proxy(s.base, k)
        for f in todo:
            t0 = time.time()
            broken.clear()
            row = {"fault": f.name, "area": f.area, "what": f.what, "result": "missed", "caught_by": None, "note": None,
                   "messages_changed": {}, "draws_per_law": f.draws}
            for group in list(f.groups) + [g for g in ALL if g not in f.groups]:
                draws = f.draws if group in ("draw", "walk") else 2000
                while True:
                    found, got, seen, changed = run_group(group, f, draws)
                    hit = found and found[0]
                    if hit is None:
                        break
                    control = run_group(group, None, draws, only=found[1])[1]
                    if not control:
                        raise RuntimeError(f"{f.name}: the control run of {found[1]} checked nothing, so {hit} proves nothing")
                    clean = control.get(hit, {"verdict": "absent", "note": ""})      # absent: an error took the place of the check's own results
                    again = clean["verdict"] in ("fail", "error")         # "info": right, but the engine never did what the check is for
                    if broken or changed and not again:
                        break
                    unlisted.append({"check": hit, "fault": f.name, "messages_changed": f"{changed} of {seen}", "first": got[hit]["note"],
                                     "again": clean["note"] if again else f"({clean['verdict']}) {clean['note']}".strip(), "stopped": bool(a.known) or not again})
                    if unlisted[-1]["stopped"]:
                        write(a.out, lab.version(), excused, rows, unlisted)
                        sys.exit(said(unlisted[-1]))
                    print(said(unlisted[-1]), flush=True)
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
            write(a.out, lab.version(), excused, rows, unlisted)
    finally:
        for k, s in servers.items():
            if k in proxies:
                proxies[k].close()
            s.__exit__()


if __name__ == "__main__":
    main()
