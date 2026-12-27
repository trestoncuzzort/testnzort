"""One command for people who run llama.cpp: fetch it (or take the user's own build), build the instruments, run the
checks and say in plain words what came out. The checks, the judging and the receipt are those of `testnzort run`."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile

from .build import build_all
from .llamacpp import LlamaServer, _lib_env
from .suite import ERROR, FAIL, INFO, INSTRUMENTS_OF, Run, run_all, usable_cores
from .tok import _sha256, fetch_family, load_family

TAG = "b13642"
# (system, machine) -> the release's CPU archive for it and the archive's SHA-256, as GitHub states it for the asset
RELEASES = {
    ("Linux", "x64"): ("ubuntu-x64.tar.gz", "2facaca94bc20f10f734bfdc1d27b031cb1f9b1f7d07b996392d109edcd4e36a"),
    ("Linux", "arm64"): ("ubuntu-arm64.tar.gz", "35a941c03ea8a9b1736fbb3bb6cc669c6f9da52897044ad142b559c432313a5a"),
    ("Darwin", "arm64"): ("macos-arm64.tar.gz", "cd5db71ee7df422755713c3d94a3efd8d4bc4c4f58b8ec16f9dc8df11273ebcc"),
    ("Windows", "x64"): ("win-cpu-x64.zip", "fc193cab4a3bc2b927936e15d541736d66e7b29946ce5e64304bf9ea42aaafb6"),
}
MACHINES = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
DEEP = {"mirror.raw", "state.context-shift"}             # the checks that run the 255-layer mirror
LONG = {"mirror.vocabulary", "actor.cuts", "schema.integer-bounds"}      # the longest of the others: 28 s of the 95 s that their module adds
DRAWN = ("draw", "moedraw", "adapter")                   # the groups that spend their time drawing tokens
# what a run covers: tokens drawn per sampling law, the groups left out, and whether the 255-layer mirror and the checks in LONG run.
# The groups `schema` (about 30 s) and `api` (about 10 s) run in every mode; they draw next to nothing.
MODES = {"quick": (2000, DRAWN, False), "default": (2000, (), True), "full": (10000, (), True)}
# the checks alone, on GitHub's Linux x64, Linux arm64, Windows and macOS runners, which have 3 or 4 processors, 2026-12-27:
# selftest.yml run 52126975083 (all three), 52146740014 and 52147765918 (default)
MINUTES = {"quick": "2 to 6 minutes", "default": "3 to 10 minutes", "full": "6 to 16 minutes"}
GROUP_NAMES = {"draw": "drawn tokens under each sampler", "moedraw": "drawn tokens of the mixture-of-experts model", "adapter": "LoRA adapters and control vectors"}


class Problem(Exception):
    """Something the user can read and act on, without a traceback."""


def release_for(system: str, machine: str) -> tuple[str, str]:
    key = (system, MACHINES.get(machine.lower(), machine))
    if key not in RELEASES:
        raise Problem(f"there is no pinned llama.cpp build for this machine ({system} {machine}). "
                      "Test your own build instead: --llama-server PATH")
    name, digest = RELEASES[key]
    return f"llama-{TAG}-bin-{name}", digest


def find_server(folder: str) -> str | None:
    for where, _, files in os.walk(folder):
        for name in ("llama-server", "llama-server.exe"):
            if name in files:
                return os.path.join(where, name)
    return None


def fetch_llama(cache: str) -> str:
    """llama.cpp's own release build for this machine, checked before it is unpacked. Returns the path of its llama-server."""
    name, digest = release_for(platform.system(), platform.machine())
    folder = os.path.join(cache, "selftest", name.removesuffix(".zip").removesuffix(".tar.gz"))
    done = os.path.join(folder, "unpacked")              # written last, so a run that was cut short starts over
    if not os.path.exists(done):
        os.makedirs(folder, exist_ok=True)
        archive = os.path.join(folder, name)
        if not os.path.exists(archive) or _sha256(archive) != digest:
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{name}"
            with urllib.request.urlopen(url, timeout=120) as r, open(archive, "wb") as f:
                shutil.copyfileobj(r, f)
            if (got := _sha256(archive)) != digest:
                raise Problem(f"{url} has the SHA-256 {got}, not the pinned {digest}; it was not unpacked or run")
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(os.path.join(folder, "llama"))
        else:
            with tarfile.open(archive) as t:
                t.extractall(os.path.join(folder, "llama"), filter="data")
        open(done, "w").close()
    server = find_server(os.path.join(folder, "llama"))
    if not server:
        raise Problem(f"no llama-server in {folder}")
    return server


def own_server(path: str) -> str:
    found = shutil.which(os.path.expanduser(path)) or shutil.which(os.path.join(os.path.expanduser(path), "llama-server"))
    if not found:
        raise Problem(f"{path} is not a program that can be run; give the path of your llama-server")
    return os.path.abspath(found)


def must_start(server: str):
    """A build that cannot start here (a missing library, another processor) is said once, not as six failed groups."""
    try:
        p = subprocess.run([server, "--version"], capture_output=True, text=True, errors="replace", timeout=120, env=_lib_env(server))
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Problem(f"{server} does not start: {e}") from None
    if p.returncode:
        raise Problem(f"{server} does not start (exit code {p.returncode}): {(p.stderr + p.stdout).strip()[-600:]}")


def must_use_the_card(server: str, model: str, log: str):
    """With TESTNZORT_GPU_LAYERS set, every engine of the run must have its layers on a graphics card, or it stops. A build
    or a machine that cannot do that is said once, before the run."""
    layers = int(os.environ.get("TESTNZORT_GPU_LAYERS", "0"))
    if layers:
        try:
            with LlamaServer(server, model, slots=1, ctx=512, gpu_layers=layers, log_path=log):
                pass
        except RuntimeError as e:
            raise Problem(f"TESTNZORT_GPU_LAYERS={layers} asks for layers on a graphics card, and {server} did not put them there: {e}\n"
                          "llama.cpp's CPU release has no code for one; give a build that has with --llama-server, or unset the variable") from None


def on_the_card(receipt: dict) -> list[str]:
    """What the engines' own logs say about the graphics card."""
    seen = list(receipt["engine"].get("offload", {}).values())
    if not seen:
        return []
    cards = sorted({f"{d['description']} ({d['device']})" for s in seen for d in s["devices"]})
    counts = [x for s in seen for x in s["layers"]]
    part = sum(on < of for on, of in counts)
    return [f"  graphics card: {', '.join(cards)}; " + (f"{part} of {len(counts)} models had only some of their layers there" if part else
            f"every layer of every model was there, in all {_count(len(seen), 'engine start', 'engine starts')}")]


def known_file() -> str:
    """In an installed package the list lies beside this module, in a clone at the top of the repository."""
    here, name = os.path.dirname(os.path.abspath(__file__)), f"llama.cpp-{TAG}.json"
    inside = os.path.join(here, "known", name)
    return inside if os.path.exists(inside) else os.path.join(here, "..", "..", "known", name)


LEFT_OUT = "left out: needs the 255-layer model"
TOO_LONG = "left out: one of the three longest tables"


def _half_seen(draws: int) -> int:
    """Percentage points by which a token of probability 0.3 must be off for the chi-square test (9 degrees of freedom,
    refuted below p = 1e-4, that is above 33.7) to refute the law half the time: 9 + draws * d^2 / (0.3 * 0.7) = 33.7."""
    return round(100 * (24.7 * 0.3 * 0.7 / draws) ** 0.5)


def coverage(receipt: dict) -> list[str]:
    """What the run covered and what it did not, from the receipt and not from the option that was given."""
    draws, left = receipt["draws_per_law"], [GROUP_NAMES.get(g, g) for g in INSTRUMENTS_OF if g not in receipt["groups"]]
    if any(r["note"] == LEFT_OUT for r in receipt["results"]):
        left.append("the checks on the 255-layer model")
    if any(r["note"] == TOO_LONG for r in receipt["results"]):
        left.append("the whole vocabulary, the table of stop strings and the table of integer bounds")
    out = [f"  covered: {len(receipt['groups'])} of {len(INSTRUMENTS_OF)} groups of checks; where tokens are drawn, {draws:,} for each sampling law"]
    if left:
        out.append("  left out: " + "; ".join(left))
    if draws < MODES["full"][0]:
        out.append(f"  how fine that is: a likely token that came {_half_seen(draws)} percentage points too often would have an even chance of being noticed "
                   f"(with --full, {MODES['full'][0]:,} tokens: {_half_seen(MODES['full'][0])} points)")
    return out


class PlainRun(Run):
    """A run that shows a count instead of a line per check, and can leave out the 255-layer mirror and the longest tables."""

    def __init__(self, *a, deep: bool = True, **kw):
        super().__init__(*a, quiet=True, **kw)
        self.deep = deep

    def attempt(self, cid, title, fn):
        if cid in DEEP | LONG and not self.deep:
            self.record(cid, title, INFO, note=LEFT_OUT if cid in DEEP else TOO_LONG)
            return
        super().attempt(cid, title, fn)

    def record(self, *a, **kw):
        super().record(*a, **kw)
        if len(self.results) % 25 == 0:
            print(f"  {len(self.results)} checks done after {time.time() - self.started:.0f} s", flush=True)


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def summary_lines(receipt: dict, outcome: dict, known: dict, *, own_build: bool) -> list[str]:
    """The end of the run in plain words."""
    s, by_id = receipt["summary"], {r["id"]: r for r in receipt["results"]}
    new = [by_id[i] for i in outcome["unexpected"]]
    failed = [r for r in new if r["verdict"] == FAIL]
    stuck = [r for r in new if r["verdict"] == ERROR]
    where = f"llama.cpp's release {TAG}" if own_build else "this build"
    out = ["", "RESULT", f"  tested: {receipt['engine'].get('version', receipt['engine']['name'])}",
           f"  {_count(s['pass'] + s['fail'] + s['error'], 'check')} in {receipt['seconds'] / 60:.1f} minutes: {s['pass']} passed, {s['fail']} failed"
           + (f", {s['error']} could not run" if s["error"] else "")]
    if outcome["known"]:
        out.append(f"  {_count(len(outcome['known']), 'failure is', 'failures are')} already known for {where}:")
        causes: dict[str, int] = {}
        for i in outcome["known"]:
            causes[known[i]["why"]] = causes.get(known[i]["why"], 0) + 1
        out += [f"    - {why} ({_count(n, 'check')})" for why, n in causes.items()]
    out.append(f"  {_count(len(failed), 'failure is', 'failures are') if failed else 'no failure is'} new" + (":" if failed else ""))
    for r in failed:
        out += [f"    - {r['id']}: {r['title']}", f"      {r['note'][:300]}"]
    if stuck:
        out.append(f"  {_count(len(stuck), 'check')} could not run:")
        out += [f"    - {r['id']}: {r['note'][:300]}" for r in stuck]
    if outcome["healed"]:
        out.append(f"  known for {where}, but right in this run: {', '.join(outcome['healed'])}")
    out += coverage(receipt)
    out += on_the_card(receipt)
    if own_build and not receipt["hardware"]["gpu_layers"]:
        out.append("  no layers were put on a GPU; to test that, set TESTNZORT_GPU_LAYERS=999 and run again")
    if new:
        out.append("  So: something is wrong that is not on the list of known bugs. The receipt has each request, what was expected and what came back.")
    elif not s["pass"]:
        out.append("  So: nothing was tested.")
    else:
        out.append("  So: on these checks the build answers correctly" + (", apart from the known bugs above." if outcome["known"] else "."))
    return out


def cmd_selftest(args):
    from .cli import _cache_dir, compare_with_known, load_known
    try:
        cache = os.path.abspath(_cache_dir())
        home = os.path.join(cache, "selftest")
        os.makedirs(home, exist_ok=True)
        receipt_path = os.path.abspath(args.receipt or os.path.join(home, "receipt.json"))
        open(receipt_path, "a").close()                          # before the run, so that a wrong path costs nothing
        known = load_known(known_file())
        if args.llama_server:
            server = own_server(args.llama_server)
        else:
            print(f"Fetching llama.cpp {TAG}, its own release build for this machine", flush=True)
            server = fetch_llama(cache)
        must_start(server)
        print("Building the test models (about 510 MB)", flush=True)
        fam = load_family(fetch_family("qwen3", cache), "qwen3")
        models = os.path.join(home, "models")
        manifest = build_all(fam, models)
        must_use_the_card(server, os.path.join(models, manifest["instruments"]["dice"]["gguf"]), os.path.join(home, "graphics-card.log"))
    except Problem as e:
        sys.exit(f"testnzort selftest: {e}")
    except OSError as e:                                         # no network, no space, no permission
        sys.exit(f"testnzort selftest: could not prepare the test: {e}")
    jobs = args.jobs or max(1, min(8, usable_cores() // 2))
    mode = "quick" if args.quick else "full" if args.full else "default"
    draws, without, deep = MODES[mode]
    print(f"Running the checks ({mode}); this took {MINUTES[mode]} on GitHub's runners with 3 or 4 processors", flush=True)
    run = PlainRun(fam, manifest, models, server, os.path.join(home, "logs"), width=jobs, draws=draws, deep=deep)
    receipt = run_all(run, tuple(g for g in INSTRUMENTS_OF if g not in without), jobs=jobs)
    receipt["mode"] = mode
    outcome = compare_with_known(receipt["results"], known, receipt["groups"])
    receipt["outcome"] = {**outcome, "known": {k: known[k]["why"] for k in outcome["known"]}}
    with open(receipt_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=1, ensure_ascii=False)
    print("\n".join(summary_lines(receipt, outcome, known, own_build=bool(args.llama_server))))
    print(f"  receipt: {receipt_path}")
    sys.exit(0 if receipt["summary"]["pass"] and not outcome["unexpected"] else 1)


def register(sub):
    t = sub.add_parser("selftest", help="fetch llama.cpp (or take your own build), run the checks and say in plain words what came out")
    t.add_argument("--llama-server", metavar="PATH", help=f"test this llama-server instead of llama.cpp's release build {TAG}")
    much = t.add_mutually_exclusive_group()
    much.add_argument("--quick", action="store_true",
                      help=f"leave out the checks on drawn tokens, on adapters and on the 255-layer model, and three long tables ({MINUTES['quick']} on GitHub's runners with 3 or 4 processors, one run on each system)")
    much.add_argument("--full", action="store_true",
                      help=f"every check, with {MODES['full'][0]:,} drawn tokens for each sampling law ({MINUTES['full']}); "
                           f"the default is every check with {MODES['default'][0]:,} ({MINUTES['default']})")
    t.add_argument("--jobs", type=int, help="how many groups of checks run at the same time (default: half the processors, at most 8)")
    t.add_argument("--receipt", metavar="FILE", help="write the full result as JSON here (default: in the cache folder)")
    t.set_defaults(fn=cmd_selftest)
