"""The list of known failures, and the planted faults, without an engine."""
import glob
import json
import os
import sys

import pytest

from testnzort import cli
from testnzort.suite import GROUPS, INSTRUMENTS_OF

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FAMILIES = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(ROOT, "src", "testnzort", "families", "*.json"))}
sys.path.insert(0, os.path.join(ROOT, "tools"))


def test_an_entry_can_differ_by_family(tmp_path):
    path = tmp_path / "known.json"
    path.write_text(json.dumps({"_build": "x", "mirror.a": {"why": "w", "observed": "one", "families": {"glm47": "two", "gpt-oss": None}}}))
    assert cli.load_known(str(path))["mirror.a"]["observed"] == "one"
    assert cli.load_known(str(path), "kimi-k2")["mirror.a"]["observed"] == "one"
    assert cli.load_known(str(path), "glm47")["mirror.a"]["observed"] == "two"
    assert cli.load_known(str(path), "gpt-oss") == {}


@pytest.mark.parametrize("path", [p for p in sorted(glob.glob(os.path.join(ROOT, "known", "*.json"))) if not p.endswith("engines.json")], ids=os.path.basename)
def test_the_list_names_real_groups_and_families(path):
    with open(path, encoding="utf-8") as f:
        entries = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    for cid, e in entries.items():
        assert cid.split(".")[0] in GROUPS and e["why"] and e["observed"], cid
        assert set(e.get("families", {})) <= FAMILIES, cid
        assert e.get("families", {}).get("qwen3") is None, cid          # its text is `observed`
        assert all(t is None or t for t in e.get("families", {}).values()), cid


def test_planted_faults_name_real_groups_and_instruments():
    from mutant_proxy import FAULTS
    kinds = {k for used in INSTRUMENTS_OF.values() for k in used}
    assert len({f.name for f in FAULTS}) == len(FAULTS)
    for f in FAULTS:
        assert set(f.groups) <= set(GROUPS) and set(f.on) <= kinds and f.what, f.name
        assert f.request or f.response or f.events or f.arguments or f.no_done, f.name
    covered = {g for f in FAULTS for g in f.groups}
    assert covered == set(GROUPS) - {"walk"}                 # the walk's faults are those of the drawn laws; it runs for each fault the others miss


def test_a_fault_on_the_command_line_changes_only_what_it_names():
    from mutant_proxy import FAULTS
    by = {f.name: f for f in FAULTS}
    assert by["experts-one"].arguments(("--x",)) == ("--x", "--override-kv", "llama.expert_used_count=int:1")
    given = ("--override-kv", "llama.expert_used_count=int:3")
    assert by["experts-one"].arguments(given) == given       # the check's own choice stands
    assert by["lora-scaled-as-1"].arguments(("--lora-scaled", "/a/tilt.gguf:0.5")) == ("--lora-scaled", "/a/tilt.gguf:1.0")
    assert by["control-sign"].arguments(("--control-vector-scaled", "/a/b.gguf:-1")) == ("--control-vector-scaled", "/a/b.gguf:1")
    assert by["control-range-ignored"].arguments(("--control-vector", "f", "--control-vector-layer-range", "1", "6")) == ("--control-vector", "f")
    assert not by["window-31"].planted_on("dice") and by["window-31"].planted_on("window")


def test_a_caught_fault_names_the_check_that_caught_it(tmp_path):
    """Also when the group runs its checks in a pool, which may start another one before it stops."""
    import concurrent.futures as cf
    from types import SimpleNamespace

    from run_mutants import Caught, MutantRun
    lab = SimpleNamespace(fam=None, manifest={}, models="", binary="")
    run, ran = MutantRun(lab, {}, None, str(tmp_path), 2000), []

    def outer(n):
        run.attempt(f"adapter.{n}", "t", lambda: run.attempt(f"adapter.{n}.inner", "t", lambda: check(n)))

    def check(n):
        ran.append(n)
        run.judge(f"adapter.{n}.stated", "t", ["wrong"] if n == 1 else [])
    with cf.ThreadPoolExecutor(1) as ex:
        jobs = [ex.submit(outer, n) for n in range(4)]
    assert isinstance(jobs[1].exception(), Caught) and ran == [0, 1]
    assert run.where["hit"] == ("adapter.1.stated", "adapter.1")


def test_the_fault_proxy_takes_many_connections_at_once():
    from mutant_proxy import Proxy
    proxy = Proxy("http://127.0.0.1:9")
    try:
        assert proxy.httpd.request_queue_size >= 64          # `moedraw` keeps 16 requests in flight and opens a connection for each
    finally:
        proxy.close()
