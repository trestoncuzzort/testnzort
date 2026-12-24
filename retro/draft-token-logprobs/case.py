"""The dice serves as the target and as its own draft model. Whatever the context, the target's distribution is the
designed one, so every generated token must be reported with the designed log-probability of its face, and its three
most likely alternatives are always faces 0, 1 and 2. Before the fix, tokens that went through the speculative path
kept a placeholder: log-probability 0.0 (p = 1) and an empty list. The same request without a draft model is the
control: it must be right on both builds."""
import math

TOL = 1e-5
N = 24
TOP = 3


def wrong_records(items, designed):
    """(position, id, reported logprob, number of alternatives) of each record that differs from the design."""
    best = sorted(designed, key=lambda t: -designed[t])[:TOP]
    bad = []
    for pos, item in enumerate(items):
        top = {t["id"]: t["logprob"] for t in item["top_logprobs"]}
        ok = (abs(item["logprob"] - designed.get(item["id"], math.inf)) <= TOL and list(top) == best
              and all(abs(top[t] - designed[t]) <= TOL for t in best))
        if not ok:
            bad.append([pos, item["id"], item["logprob"], len(top)])
    return bad


def check(lab):
    _, ids, dist = lab.dice()
    designed = {t: math.log(p) for t, p in zip(ids, dist.faces)}
    gguf = f"{lab.models}/{lab.manifest['instruments']['dice']['gguf']}"
    draft = ("-md", gguf, "--spec-type", "draft-simple", "--spec-draft-n-max", "4")
    seen = {}
    for name, args in (("no_draft", ()), ("draft", draft)):
        with lab.server("dice", slots=1, args=args) as srv:
            r = srv.completion("x", n_predict=N, n_probs=TOP, seed=1)
        items = r["completion_probabilities"]
        seen[name] = {"records": len(items), "wrong": wrong_records(items, designed),
                      "drafted": r["timings"].get("draft_n", 0), "accepted": r["timings"].get("draft_n_accepted", 0)}
    if seen["no_draft"]["wrong"] or seen["no_draft"]["records"] != N or not seen["draft"]["accepted"]:
        raise RuntimeError(f"the control is wrong or no drafted token was accepted: {seen}")
    ok = seen["draft"]["records"] == N and not seen["draft"]["wrong"]
    return {"ok": ok, "expected": f"{N} records, none wrong, with and without a draft model; "
                                  "wrong lists [position, token id, reported logprob, number of alternatives]",
            "observed": seen}
