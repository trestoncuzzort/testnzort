"""The dice never ends its turn and every face is one digit and one token, so with max_tokens 8 each of the two choices
is 8 digits and ends once, with finish_reason "length". Each choice's last chunk must carry that choice's index.
Before the fix both last chunks said index 0, so choice 1 never finished.

Reasoning extraction is off because of another fault, present in both builds: see notes.md."""


def check(lab):
    faces, _, _ = lab.dice()
    with lab.server("dice", slots=2, args=("--reasoning-format", "none")) as srv:
        events = srv.chat_stream({"messages": [{"role": "user", "content": "go"}], "n": 2, "max_tokens": 8, "temperature": 1.0, "seed": 5})
    text, finishes = {}, []
    for c in (c for ev in events for c in ev.get("choices", [])):
        text[c["index"]] = text.get(c["index"], "") + (c["delta"].get("content") or "")
        if c.get("finish_reason"):
            finishes.append([c["index"], c["finish_reason"]])
    finishes.sort()
    errors = [ev["error"] for ev in events if "error" in ev]
    ok = (not errors and finishes == [[0, "length"], [1, "length"]] and sorted(text) == [0, 1]
          and all(len(t) == 8 and set(t) <= set(faces) for t in text.values()))
    observed = {"text per choice": {str(k): text[k] for k in sorted(text)}, "finish chunks [index, reason]": finishes}
    if errors:
        observed["errors"] = errors
    return {"ok": ok, "expected": {"digits per choice": {"0": 8, "1": 8}, "finish chunks [index, reason]": [[0, "length"], [1, "length"]]},
            "observed": observed}
