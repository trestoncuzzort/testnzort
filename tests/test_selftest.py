"""The one-command self-test, without an engine and without the network."""
import json
import os

import pytest

from testnzort import cli
from testnzort import selftest as T

KNOWN = cli.load_known(T.known_file())


def receipt(*results, gpu_layers=0):
    rows = [{"id": i, "title": "a title", "verdict": v, "expected": 1, "observed": o, "note": n, "request": None} for i, v, o, n in results]
    s = {k: sum(r["verdict"] == k for r in rows) for k in ("pass", "fail", "info", "error")}
    return {"engine": {"name": "llama.cpp"}, "hardware": {"gpu_layers": gpu_layers}, "seconds": 60, "summary": s, "results": rows,
            "groups": ["mirror"], "draws_per_law": 2000}


def summary(r, **kw):
    outcome = cli.compare_with_known(r["results"], KNOWN, r["groups"])
    return "\n".join(T.summary_lines(r, outcome, KNOWN, **{"own_build": False, **kw}))


def test_every_platform_has_an_archive_and_a_digest():
    for (system, machine), (name, digest) in T.RELEASES.items():
        assert T.release_for(system, machine) == (f"llama-{T.TAG}-bin-{name}", digest)
        assert len(digest) == 64 and name.endswith((".zip", ".tar.gz"))
    assert T.release_for("Windows", "AMD64") == T.release_for("Windows", "x64")
    assert T.release_for("Linux", "aarch64") == T.release_for("Linux", "arm64")
    for unsupported in (("Darwin", "x86_64"), ("Linux", "riscv64"), ("FreeBSD", "amd64")):
        with pytest.raises(T.Problem, match="--llama-server"):
            T.release_for(*unsupported)


def test_a_wrong_archive_is_never_unpacked(tmp_path, monkeypatch):
    fake = tmp_path / "fake"
    fake.write_bytes(b"not the release")
    monkeypatch.setattr(T, "release_for", lambda *a: ("llama-x.tar.gz", "0" * 64))
    monkeypatch.setattr(T.urllib.request, "urlopen", lambda *a, **k: open(fake, "rb"))
    with pytest.raises(T.Problem, match="not the pinned"):
        T.fetch_llama(str(tmp_path / "cache"))
    assert T.find_server(str(tmp_path)) is None
    assert not (tmp_path / "cache" / "selftest" / "llama-x" / "unpacked").exists()


def test_the_summary_tells_known_failures_from_new_ones():
    known = ("mirror.records.user-unicode", "fail", "254 records for 256 generated tokens", "")
    text = summary(receipt(("dice.x", "pass", 1, ""), known))
    assert "1 failure is already known for this build" in text and "no failure is new" in text and "issues/31451" in text
    text = summary(receipt(("dice.x", "fail", 2, "wrong by 1"), known))
    assert "1 failure is new" in text and "wrong by 1" in text and "not on the list" in text
    looks_different = ("mirror.records.user-unicode", "fail", "3 records", "")
    assert "1 failure is new" in summary(receipt(("dice.x", "pass", 1, ""), looks_different))
    text = summary(receipt(("dice.x", "pass", 1, ""), ("dice.start", "error", None, "exited with code 1")))
    assert "1 could not run" in text and "exited with code 1" in text and "not on the list" in text


def test_the_users_own_build_is_not_called_the_release():
    fixed = receipt(("mirror.records.user-unicode", "pass", 1, ""))
    text = summary(fixed, own_build=True)
    assert f"known for llama.cpp's release {T.TAG}, but right in this run" in text and "TESTNZORT_GPU_LAYERS" in text


def test_quick_leaves_out_only_the_deep_model(tmp_path):
    ran = []
    for deep in (True, False):
        run = T.PlainRun(None, {}, "", None, str(tmp_path), deep=deep)
        for cid in ("mirror.raw", "state.context-shift", "mirror.text"):
            run.attempt(cid, "t", lambda c=cid, d=deep: ran.append((d, c)))
        assert [r["note"] for r in run.results] == ([] if deep else [T.LEFT_OUT] * 2)
    assert [c for d, c in ran if d] == ["mirror.raw", "state.context-shift", "mirror.text"]
    assert [c for d, c in ran if not d] == ["mirror.text"]


def test_quick_leaves_out_the_longest_tables_and_says_so(tmp_path):
    ran = []
    for deep in (True, False):
        run = T.PlainRun(None, {}, "", None, str(tmp_path), deep=deep)
        for cid in sorted(T.LONG):
            run.attempt(cid, "t", lambda c=cid, d=deep: ran.append((d, c)))
    assert ran == [(True, c) for c in sorted(T.LONG)] and [r["note"] for r in run.results] == [T.TOO_LONG] * len(T.LONG)
    assert "the whole vocabulary" in "\n".join(T.coverage({"results": run.results, "groups": list(T.INSTRUMENTS_OF), "draws_per_law": 2000}))


def test_the_summary_says_what_was_covered():
    """The line follows the receipt, so it cannot claim more than what ran."""
    every = list(T.INSTRUMENTS_OF)
    r = {**receipt(("dice.x", "pass", 1, "")), "groups": every, "draws_per_law": 10000}
    assert T.coverage(r) == [f"  covered: {len(every)} of {len(every)} groups of checks; where tokens are drawn, 10,000 for each sampling law"]
    text = "\n".join(T.coverage({**r, "draws_per_law": 2000}))
    assert "2,000 for each" in text and "came 5 percentage points" in text and "10,000 tokens: 2 points" in text and "left out" not in text
    draws, without, deep = T.MODES["quick"]
    left = receipt(("dice.x", "pass", 1, ""), ("mirror.raw", "info", None, T.LEFT_OUT))
    text = "\n".join(T.coverage({**left, "groups": [g for g in every if g not in without], "draws_per_law": draws}))
    assert all(T.GROUP_NAMES[g] in text for g in without) and "the 255-layer model" in text


def test_the_modes_name_real_groups():
    assert T.MODES["default"][1] == T.MODES["full"][1] == () and set(T.MODES) == set(T.MINUTES)
    assert set(T.DRAWN) < set(T.INSTRUMENTS_OF) and set(T.DRAWN) == set(T.GROUP_NAMES)


def test_a_path_that_is_no_program_is_said_plainly(tmp_path):
    with pytest.raises(T.Problem, match="is not a program"):
        T.own_server(str(tmp_path / "llama-server"))


def test_the_known_list_belongs_to_the_pinned_build():
    with open(T.known_file(), encoding="utf-8") as f:
        assert T.TAG in json.load(f)["_build"]
    assert os.path.basename(T.known_file()) == f"llama.cpp-{T.TAG}.json"
