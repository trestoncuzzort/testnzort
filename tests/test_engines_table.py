"""The table of the engines workflow: every complaint needs a cause, and one without a cause is not hidden."""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from engines_table import parts  # noqa: E402

RULES = {"rules": [{"id": "one", "engine": "x", "title": "one choice", "class": "documented", "why": "Its page says so.", "note": "choice indexes", "check": "n-choices"}]}


def table(tmp_path, *notes):
    results = [{"id": "draw.n-choices", "verdict": "fail", "note": n} for n in notes] + [{"id": "draw.top-p", "verdict": "pass", "note": ""}]
    (tmp_path / "x.json").write_text(json.dumps({"engine": {"name": "x", "version": "1"}, "family": "qwen3", "results": results}))
    rules = tmp_path / "rules"
    rules.write_text(json.dumps(RULES))
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "engines_table.py"), str(tmp_path), "--rules", str(rules)], capture_output=True, text=True)


def test_a_reply_is_one_complaint_and_the_rest_are_their_own():
    assert parts("content 'a; b'; tool calls []; no usage") == ["content 'a; b'; tool calls []", "no usage"]


def test_every_failure_has_a_cause(tmp_path):
    r = table(tmp_path, "choice indexes [0]")
    assert r.returncode == 0 and "| x | 1 | qwen3 | draw | 1 | 1 | 0 | 0 | 1 |" in r.stdout and "Not classified" not in r.stdout


def test_a_complaint_without_a_cause_is_listed_beside_an_explained_one(tmp_path):
    r = table(tmp_path, "choice indexes [0]; no usage")
    assert r.returncode == 1 and "`draw.n-choices`: no usage" in r.stdout
