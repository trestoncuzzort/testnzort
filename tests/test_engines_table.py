"""The table of the engines workflow: every complaint needs a cause, and one without a cause is not hidden."""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from engines_table import parts  # noqa: E402

RULES = {"rules": [{"id": "one", "engine": "x", "title": "one choice", "class": "documented", "why": "Its page says so.", "note": "choice indexes", "check": "n-choices"}]}


def table(tmp_path, *notes, rules=RULES):
    results = [{"id": "draw.n-choices", "verdict": "fail", "note": n} for n in notes] + [{"id": "draw.top-p", "verdict": "pass", "note": ""}]
    (tmp_path / "x.json").write_text(json.dumps({"engine": {"name": "x", "version": "1"}, "family": "qwen3", "results": results}))
    file = tmp_path / "rules"
    file.write_text(json.dumps(rules))
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "engines_table.py"), str(tmp_path), "--rules", str(file)], capture_output=True, text=True)


def test_a_reply_is_one_complaint_and_the_rest_are_their_own():
    assert parts("content 'a; b'; tool calls []; no usage") == ["content 'a; b'; tool calls []", "no usage"]


def test_every_failure_has_a_cause(tmp_path):
    r = table(tmp_path, "choice indexes [0]")
    assert r.returncode == 0 and "| x | 1 | qwen3 | draw | 1 | 1 | 0 | 0 | 1 |" in r.stdout and "Not classified" not in r.stdout


def test_a_complaint_without_a_cause_is_listed_beside_an_explained_one(tmp_path):
    r = table(tmp_path, "choice indexes [0]; no usage")
    assert r.returncode == 1 and "`draw.n-choices`: no usage" in r.stdout


def test_a_long_note_ends_after_a_whole_complaint_and_says_what_is_left_out(tmp_path):
    from testnzort.suite import complaints
    bad = [f"record {i}: the alternatives are 5, 0, the most likely tokens are 0, 1" for i in range(16)]
    note = complaints(bad)
    shown = parts(note)
    assert shown == bad[:len(shown)] and 600 <= len(note) < 700 and note.endswith(f"; {16 - len(shown)} more not shown")
    assert note.startswith("; ".join(bad)[:600])                     # nothing that a rule or a known failure found before is lost
    assert complaints(bad[:3]) == "; ".join(bad[:3]) and complaints([]) == "" and len(complaints(["x" * 9000, "y"])) < 2050
    rules = {"rules": [{**RULES["rules"][0], "note": "the most likely tokens are"}]}
    r = table(tmp_path, note, rules=rules)
    assert r.returncode == 0 and f"leave out {16 - len(shown)} further complaints" in r.stderr
    old = "; ".join(bad)[:600]                                       # as in receipts from before: the end has lost the phrase
    assert "the most likely tokens are" not in parts(old)[-1] and table(tmp_path, old, rules=rules).returncode == 0
    r = table(tmp_path, ("; ".join(bad)[:560] + "; record 9: 3 alternatives, 2 were asked for")[:600].ljust(600, "."), rules=rules)
    assert r.returncode == 1 and "record 9: 3 alternatives" in r.stdout                 # another complaint in that place still shows


def test_the_rule_for_a_list_that_is_one_too_long():
    from engines_table import causes_of
    with open(os.path.join(ROOT, "known", "engines.json"), encoding="utf-8") as f:
        rules = json.load(f)["rules"]
    fault = {"id": "dice.reported.short-list", "note": "record 0: 3 alternatives, 2 were asked for; record 1: 4 alternatives, 2 were asked for"}
    assert causes_of(rules, "llama-cpp-python", "qwen3", fault) == (["lcp-short-list"], ["record 1: 4 alternatives, 2 were asked for"])
