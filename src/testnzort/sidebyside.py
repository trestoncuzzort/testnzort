"""Do two requests really run side by side? Told from when the tokens of two streamed replies arrive.

The time from sending a request to its last byte is no measure of it: a request that waits in the engine's queue until the
other one has ended "overlaps" with it as well. llama.cpp does that with requests whose adapters differ
(server_slot::can_batch_with in tools/server/server-context.cpp)."""
from __future__ import annotations

import concurrent.futures as cf
import threading

SHARE = 0.25        # of the tokens of the shorter reply; two replies in a queue have none, but for a reader that woke up late


class Timed:
    """An engine whose /completion replies are streamed and put together again, with the time each token arrived."""

    def __init__(self, srv):
        self.srv, self.completion_body = srv, srv.completion_body
        self.arrived: list[list[float]] = []        # one list for each request, in order

    def post(self, path: str, body: dict) -> dict:
        events = self.srv.post_stream(path, body)
        if errors := [e["error"] for e in events if "error" in e]:
            raise RuntimeError(f"error event in the stream: {errors[0]}")
        reply = dict(events[-1]) if events else {}
        told = [(e, t) for e, t in zip(events, events.times) if not e.get("stop")]
        reply["tokens"] = [t for e, _ in told for t in e.get("tokens") or []]
        reply["completion_probabilities"] = [x for e in events for x in e.get("completion_probabilities") or []]
        self.arrived.append([t for e, t in told for _ in e.get("tokens") or []])
        return reply


def shared(a: list[list[float]], b: list[list[float]]) -> tuple[int, int]:
    """Of two clients that sent their requests one by one: (tokens of either that arrived while a reply to the other was
    under way, tokens of the client with fewer). The first number is the smaller of the two clients' counts."""
    def during(mine, other):
        return sum(any(r[0] < t < r[-1] for r in other if r) for times in mine for t in times)
    return min(during(a, b), during(b, a)), min(sum(map(len, a)), sum(map(len, b)))


def at_once(jobs: list) -> list:
    """Run two functions at the same moment, each in a thread of its own."""
    gate = threading.Barrier(len(jobs))

    def go(job):
        gate.wait()
        return job()
    with cf.ThreadPoolExecutor(len(jobs)) as ex:
        return list(ex.map(go, jobs))


def verdict(both: int, of: int, why: str = "") -> dict:
    """What Run.judge is to be told: a note, and `idle` when the two did not run side by side."""
    said = f"{both} of {of} tokens arrived while the other reply was under way"
    return {"note": said, "idle": "" if of and both >= SHARE * of else f"not side by side here: {said}{why}. Both replies are right"}
