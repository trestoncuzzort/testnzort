#!/usr/bin/env python3
"""Turn the receipts of an engines run into a table, with a cause and a class for every failure.

    gh run download RUN_ID -D results
    python tools/engines_table.py results --url https://github.com/.../runs/RUN_ID --out docs/drafts/engines.md

The causes are in known/engines.json, each found by reading the engine's source or documentation. A failure that no rule
describes is printed and listed as not classified, and the script ends with 1, so a new failure cannot hide.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = ("dice", "draw", "mirror", "actor", "window")
REPLY = r"content |reasoning |tool calls |finish_reason "
HEADS = REPLY + (r"|no usage|streamed |usage |the reply has|prompt_tokens|completion_tokens|total_tokens|choice |the choices|a choice |a chunk|a tool call|"
                 r"two tool calls|tool call type|the text came|record \d+: |\d+ records|the records|the stream|no delta|no finish_reason|text or tool calls|the frequencies|too many")


LEFT_OUT = r"; (\d+) more not shown$"           # written by testnzort.suite.complaints
OLD_LIMIT = 600                                 # receipts made before that function have notes cut at this length, in the middle of a word


def parts(note: str) -> list[str]:
    """The separate complaints in a check's note. What a reply got wrong (text, reasoning, calls, finish) is one complaint."""
    note = re.sub(LEFT_OUT, "", note)
    pieces = re.split(rf"; (?={HEADS})", note)
    reply = [p for p in pieces if re.match(REPLY, p)]
    return (["; ".join(reply)] if reply else []) + [p for p in pieces if not re.match(REPLY, p)]


def causes_of(rules, engine, family, result) -> tuple[list[str], list[str]]:
    """(ids of the causes that explain this failure, complaints that none explains)"""
    found, left, explained = [], [], []
    shape = lambda text: re.sub(r"\d+", "0", text)
    pieces = parts(result["note"])
    for part in pieces:
        rule = next((r for r in rules if r["engine"] == engine and family in r.get("families", [family]) and re.search(r.get("check", ""), result["id"])
                     and re.search(r["note"], part, re.S)), None)
        if rule is None:
            # an old note's cut end: the beginning of a complaint that was explained before it, but for the numbers
            if not (len(result["note"]) == OLD_LIMIT and part is pieces[-1] and any(e.startswith(shape(part)) for e in explained)):
                left.append(part)
            continue
        explained.append(shape(part))
        if rule["id"] not in found:
            found.append(rule["id"])
    return found, left


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--url", default="", help="address of the run the receipts come from")
    p.add_argument("--rules", default=os.path.join(HERE, "..", "known", "engines.json"))
    p.add_argument("--out")
    a = p.parse_args()
    with open(a.rules, encoding="utf-8") as f:
        rules = json.load(f)["rules"]
    order = {r["id"]: i for i, r in enumerate(rules, 1)}
    rows, hits, unknown, versions, unseen = [], collections.defaultdict(lambda: collections.defaultdict(list)), [], {}, 0
    for path in sorted(glob.glob(os.path.join(a.folder, "**", "*.json"), recursive=True)):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        if "results" not in r:
            continue
        engine, family = r["engine"]["name"], r["family"]
        versions[engine] = r["engine"].get("version", "?")
        for g in GROUPS:
            mine = [c for c in r["results"] if c["id"].split(".")[0] == g]
            if not mine:
                continue
            n = collections.Counter(c["verdict"] for c in mine)
            why = set()
            for c in mine:
                if c["verdict"] in ("fail", "error"):
                    found, left = causes_of(rules, engine, family, c)
                    unseen += sum(int(n) for n in re.findall(LEFT_OUT, c["note"]))
                    why |= {order[i] for i in found}
                    for i in found:
                        hits[i][family].append(c["id"])
                    for text in left:
                        unknown.append((engine, family, c["id"], text))
            rows.append((engine, versions[engine], family, g, n["pass"], n["fail"], n["error"], n["info"], ", ".join(map(str, sorted(why)))))
    rows.sort(key=lambda r: (r[0], r[2], GROUPS.index(r[3])))
    out = ["# Other engines, all eight families", "", "Made by `tools/engines_table.py` from the receipts of " + (f"[this run]({a.url})" if a.url else "a run") +
           " of the `engines` workflow, on GitHub's runners without a graphics card. Do not edit by hand.", "",
           "*Could not run* counts checks that ended in an error, such as an HTTP 500. *Not judged* counts checks that do not apply. The numbers under "
           "*causes* point to the list below.", "", "| Engine | Version | Family | Group | Passed | Failed | Could not run | Not judged | Causes |", "|---|---|---|---|--:|--:|--:|--:|---|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    total = collections.defaultdict(collections.Counter)
    for r in rows:
        total[(r[0], r[1])].update(passed=r[4], failed=r[5] + r[6])
    out += ["", "## Totals", "", "| Engine | Version | Passed | Failed or could not run |", "|---|---|--:|--:|"]
    out += [f"| {e} | {v} | {t['passed']} | {t['failed']} |" for (e, v), t in sorted(total.items())]
    out += ["", "## Causes", "", "`defect`: the engine contradicts a definition, which is named. `difference`: defensible either way. `documented`: the engine's own "
            "documentation says so. `suite`: testnzort is wrong for this engine or family.", ""]
    for r in rules:
        if r["id"] not in hits:
            continue
        out += [f"### {order[r['id']]}. {r['engine']}: {r['title']}", "", f"**{r['class']}.** {r['why']}", ""]
        same = collections.defaultdict(list)
        for family, checks in hits[r["id"]].items():
            same[tuple(sorted(set(checks)))].append(family)
        out += [f"- {', '.join(sorted(families))}: " + ", ".join(f"`{c}`" for c in checks) for checks, families in same.items()] + [""]
    if unknown:
        out += ["## Not classified", ""] + [f"- {e}, {f}, `{c}`: {t[:200]}" for e, f, c, t in unknown] + [""]
    text = "\n".join(out)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
    for e, f, c, t in unknown:
        print(f"not classified: {e} {f} {c}: {t[:260]}", file=sys.stderr)
    print(f"{len(rows)} rows, {sum(len(v) for h in hits.values() for v in h.values())} explained failures, {len(unknown)} not classified" +
          (f"; the notes leave out {unseen} further complaints of the same checks" if unseen else ""), file=sys.stderr)
    sys.exit(1 if unknown or not rows else 0)


if __name__ == "__main__":
    main()
