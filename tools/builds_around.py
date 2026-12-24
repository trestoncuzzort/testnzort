"""Find llama.cpp's release builds on either side of a commit.

usage: python tools/builds_around.py COMMIT_SHA
Prints the last build before the commit and the first build that contains it, among the tags that have a Linux x64
release archive (some tags have none). Uses `git ls-remote` for the tags and the `gh` command for the commit history.
"""
import json
import subprocess
import sys

REPO = "ggml-org/llama.cpp"


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def tags():
    out = {}
    for line in sh("git", "ls-remote", "--tags", f"https://github.com/{REPO}").splitlines():
        sha, ref = line.split("\t")
        name = ref.removeprefix("refs/tags/").removesuffix("^{}")
        if name[:1] == "b" and name[1:].isdigit():
            out[sha] = name
    return out


def released(tag):
    p = subprocess.run(["gh", "api", f"repos/{REPO}/releases/tags/{tag}", "--jq", ".assets[].name"], capture_output=True, text=True)
    return any(f"{tag}-bin-ubuntu-x64." in name for name in p.stdout.split())


def main():
    fix = sys.argv[1]
    by_sha = tags()
    by_num = sorted((int(t[1:]), sha) for sha, t in by_sha.items())
    history = json.loads(sh("gh", "api", f"repos/{REPO}/commits?sha={fix}&per_page=100"))
    full = history[0]["sha"]
    before = next((by_sha[c["sha"]] for c in history[1:] if c["sha"] in by_sha and released(by_sha[c["sha"]])), None)
    after = by_sha.get(full)
    if after and not released(after):
        after = None
    if after is None and before:
        for num, sha in by_num:
            if num > int(before[1:]):
                status = json.loads(sh("gh", "api", f"repos/{REPO}/compare/{full}...{sha}"))["status"]
                if status in ("ahead", "identical") and released(f"b{num}"):
                    after = f"b{num}"
                    break
    print(json.dumps({"commit": full, "date": history[0]["commit"]["committer"]["date"], "before": before, "after": after}))


main()
