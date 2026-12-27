"""The checks for the window instrument: against its design with the numpy reference, and against an engine."""
from __future__ import annotations

import concurrent.futures as cf
import os
import random

import numpy as np

from . import refolmo as R
from . import window as W
from .chat import render
from .instruments import BETA, readback
from .llamacpp import NEUTRAL, HttpError, message_view


# ---- without an engine ---------------------------------------------------------------------------------------------

def check_window(vocab: int, cycle: dict, ids: dict, length: int = 300) -> tuple[bool, str]:
    """The reference must give the designed token at every position, with the right window and with each wrong one."""
    inst = W.build_window(vocab, cycle, **ids)
    meta, rng = inst.meta, np.random.default_rng(4)
    ordinary = np.array([t for t in range(vocab) if t not in cycle])
    x = [int(t) for t in rng.choice(ordinary, size=length, replace=False)]
    if cycle:
        x[0] = next(iter(cycle))
    logits = R.forward(inst.config, inst.tensors, x, list(range(length)))
    top2 = np.sort(np.partition(logits, -2, axis=-1)[:, -2:], -1)
    lead = {float(v) for v in top2[:, 1] - top2[:, 0]}
    if logits.argmax(-1).tolist() != [readback(cycle, x[max(t - meta["delay"], 0)]) for t in range(length)]:
        return False, "wrong token at some position"
    if lead != {2 * BETA}:
        return False, f"the right token leads by {min(lead)!r} to {max(lead)!r}, not by exactly {2 * BETA:.0f}"

    prompt, n_new = x[:meta["window"] + 8], max(W.signatures(meta)) + 1
    replies, named = {}, W.faults(meta)
    for d, (kinds, size) in W.signatures(meta).items():        # the same weights, run by an engine with other windows
        wrong = {**inst.config, "layer_types": list(kinds), "sliding_window": size}
        reply = W.expect(meta, prompt, n_new, cycle, kinds=kinds, window=size)
        seq = prompt + reply
        got = R.forward(wrong, inst.tensors, seq, list(range(len(prompt) - 1, len(seq) - 1))).argmax(-1).tolist()
        if got != reply:
            return False, f"with the layers {kinds} and a window of {size} the reference does not read {d} places back"
        replies[tuple(reply)] = d
    if len(replies) != len(W.signatures(meta)):
        return False, "two of the faults give the same reply"
    first, held = 139, 159                                     # a prompt of 140 tokens again, on a state of it and 19 more
    oldest = held - meta["window"]
    short = W.expect_short(meta, x[:140], meta["period"], cycle, first=first, oldest=oldest)
    seq = x[:140] + short
    got = R.forward(inst.config, inst.tensors, seq, list(range(139, len(seq) - 1)), lost=(first, oldest)).argmax(-1).tolist()
    if got != short or short == W.expect(meta, x[:140], len(short), cycle):
        return False, "with cells missing from a kept state the reference does not give the reply worked out for it"
    shown = ", ".join(f"{name} {W.delay(meta['aims'], *v)}" for name, v in named.items())
    return True, (f"right at all {length} positions, lead exactly {2 * BETA:.0f}; reads {meta['delay']} places back; "
                  f"{len(replies)} choices of windows give {len(replies)} different replies ({shown}); "
                  "a kept state without its older windowed cells gives the reply worked out for it")


# ---- against an engine ---------------------------------------------------------------------------------------------

LENGTHS = (2, 10, 31, 32, 33, 107, 300, 1500)    # one token would not do: its reply is that token for ever, whatever the window
CUTS = (1, 31, 32, 33, 100, 300)
SMALL = ("-b", "64", "-ub", "64")          # llama.cpp then keeps 256 cells for windowed layers, so they are soon reused
WORDS = ("amber basil cedar delta ember fjord grove heron inlet jetty kiosk lemon maple nylon ocean piano quartz raven sedan "
         "tulip umbra vivid walnut xenon yacht zebra").split()


def window_checks(run):
    meta, fam = run.manifest["instruments"]["window"]["meta"], run.fam
    cycle = {int(k): int(v) for k, v in meta["cycle"].items()}
    ordinary = [t for t in range(1000, min(100000, fam.vocab)) if t not in cycle and t not in fam.added]
    period = meta["period"]
    full = max(W.signatures(meta)) + 1     # a reply this long shows the prompt's end even with no window at all
    # One period names every one of the last 107 tokens of the prompt. A shorter reply leaves the last ones out, and those are
    # what tells prompts with a shared start apart. It is also long enough for what the first layer misses, which reaches the
    # reply only after the moves of the other two layers, 44 + 31 = 75 positions later.
    brief = period

    def enough(ctx) -> int:
        """Prompts hold no token twice, so after one this long each single token of a reply tells how far back it was read."""
        return brief if len(ctx) >= full else full

    def body_of(ctx, n=None, **kw):
        return {**NEUTRAL, "prompt": list(ctx), "n_predict": n or enough(ctx), "temperature": 0.0, "return_tokens": True, "cache_prompt": True, **kw}

    def ask(srv, ctx, n=None, **kw):
        r = srv.post("/completion", body_of(ctx, n, **kw))
        return r["tokens"], (r.get("timings") or {}).get("cache_n"), r

    def judge(cid, title, ctx, got, n=None, *, note="", idle="", bad=(), **kw):
        n = n or enough(ctx)
        want = W.expect(meta, ctx, n, cycle)
        wrong = [] if got == want else [W.explain(meta, ctx, got, cycle) if got != want[:len(got)] else f"{len(got)} tokens, {n} were asked for"]
        run.judge(cid, title, wrong + list(bad), note=note, idle=idle, expected=kw.pop("expected", want), observed=kw.pop("observed", got),
                  request=kw.pop("request", None) or body_of(ctx, n))

    def lengths():
        rng = random.Random(20261227)
        with run.server("window", slots=1, ctx=4096, tag="-length") as srv:
            for n in LENGTHS:
                ctx = rng.sample(ordinary, n)
                got, _, _ = ask(srv, ctx, full, cache_prompt=False)
                judge(f"window.length.{n}", f"after a prompt of {n} tokens each layer looks back exactly as far as its window allows", ctx, got, full,
                      request=body_of(ctx, full, cache_prompt=False))

    def reuse(name, args, first_reply):
        """A second request that shares its beginning with the first, and a third that goes on from the second."""
        rng = random.Random(20261228)
        with run.server("window", slots=1, ctx=4096, args=args, tag="-reuse-" + name) as srv:
            def case(label, title, second_of, must_reuse=False):
                a = rng.sample(ordinary, 600)
                one, _, _ = ask(srv, a, first_reply)
                b = second_of(a + one)
                two, kept, _ = ask(srv, b)
                c = b + two + rng.sample(ordinary, 20)
                three, kept3, _ = ask(srv, c)
                steps = [{"prompt": a, "n_predict": first_reply}, {"prompt": b, "n_predict": enough(b)}, {"prompt": c, "n_predict": enough(c)}]
                bad = []
                for what, ctx, got, n in (("first", a, one, first_reply), ("third", c, three, enough(c))):
                    if got != W.expect(meta, ctx, n, cycle):
                        bad.append(f"{what} request: {W.explain(meta, ctx, got, cycle)}")
                if not kept and (must_reuse or not kept3):     # after a cut an engine may have to read the prompt again, but not both times
                    bad.append("nothing was reused, so nothing was tested")
                judge(f"window.reuse.{name}.{label}", title, b, two, bad=bad, note=f"{kept} of {len(b)} tokens reused, then {kept3} of {len(c)}",
                      request=steps)

            case("same", "the same prompt again", lambda s: s[:600])
            case("continue", "a prompt that goes on from the first reply", lambda s: s + rng.sample(ordinary, 25), must_reuse=True)
            for r in CUTS:
                case(f"cut-{r}", f"a prompt that leaves the first one and its reply {r} tokens before their end",
                     lambda s, r=r: s[:-r] + rng.sample(ordinary, 20))

    def branch():
        """Prompts that share a start of 300 tokens and end in 15 of their own, with an unrelated prompt in between: a system
        prompt and new questions. The first two follow each other directly, which makes llama.cpp keep a checkpoint at the
        place where they part; every later one goes back to it."""
        rng, bad, steps, kept = random.Random(20261227), [], [], []
        tokens = rng.sample(ordinary, 300 + 5 * 15 + 3 * 200)
        start, rest = tokens[:300], iter(tokens[300:])
        with run.server("window", slots=1, ctx=4096, tag="-branch") as srv:
            for i in range(5):
                if i > 1:
                    other = [next(rest) for _ in range(200)]
                    ask(srv, other, 1)
                    steps.append({"prompt": other, "n_predict": 1})
                ctx = start + [next(rest) for _ in range(15)]
                got, n_kept, _ = ask(srv, ctx)
                kept.append(n_kept)
                steps.append({"prompt": ctx, "n_predict": enough(ctx)})
                if got != W.expect(meta, ctx, enough(ctx), cycle):
                    bad.append(f"prompt {i + 1}, {n_kept} tokens reused: {W.explain(meta, ctx, got, cycle)}")
        run.judge("window.branch", "prompts that part at the same place, with another prompt in between, are each read back right", bad,
                  note=f"tokens reused: {kept}",
                  idle="" if any(kept[1:]) else "no prompt took up the shared start from the cache, so nothing was tested", expected="5 right replies", observed={"reused": kept, "wrong": bad}, request=steps)

    def shift(name, title, keep):
        """Each head looks at most 44 places back, at positions a context shift never removes, and what it finds there was
        worked out before the shift. So the reply goes on as if nothing had been dropped."""
        rng, n = random.Random(20261229), 800
        ctx = rng.sample(ordinary, 60)
        with run.server("window", slots=1, ctx=512, args=("--context-shift", "--swa-full") + SMALL, tag="-shift-" + name) as srv:
            got, _, r = ask(srv, ctx, n, n_keep=keep)
        judge(f"window.shift.{name}", title, ctx, got, n, bad=[] if r.get("truncated") else ["the context was never shifted, so nothing was tested"],
              request=body_of(ctx, n, n_keep=keep))

    def full_context():
        """Without --swa-full the cache of the windowed layers is smaller than the other one, and llama.cpp then switches
        context shift off and ends the reply at the end of the context. (With its default batches this context would be
        small enough for both caches to have one size.)"""
        ctx = random.Random(20261230).sample(ordinary, 60)
        with run.server("window", slots=1, ctx=512, args=("--context-shift",) + SMALL, tag="-full") as srv:
            got, _, r = ask(srv, ctx, 900)
        want = W.expect(meta, ctx, 900, cycle)
        bad = [] if got and got == want[:len(got)] else [W.explain(meta, ctx, got, cycle)]
        if len(got) < min(900, 512 - len(ctx) - 1):
            bad.append(f"the reply ends after {len(got)} tokens, with room for {512 - len(ctx)}")
        if len(got) < 900 and not r.get("truncated"):
            bad.append("the reply ends early and is not marked as truncated")
        run.judge("window.shift.refused", "a context that cannot be shifted: the reply is right up to where it stops", bad,
                  note=f"{len(got)} tokens after a prompt of {len(ctx)} in a context of 512", expected=want[:len(got)], observed=got, request=body_of(ctx, 900))

    def restore(name, args):
        from .suite import slot_file_faults
        rng = random.Random(20261231)
        folder = os.path.join(run.work_dir, "slots")
        os.makedirs(folder, exist_ok=True)
        # without the prompt cache in memory, which would hand the same tokens back if the restore did nothing
        with run.server("window", slots=1, ctx=4096, args=args + ("--slot-save-path", folder + os.sep, "--cache-ram", "0"), tag="-restore-" + name) as srv:
            for n in (20, 150, 900):
                for label, title, next_of in (
                        ("same", "the same prompt", lambda s: s),
                        ("continue", "a longer prompt", lambda s: s + rng.sample(ordinary, 20)),
                        ("cut", "a prompt that leaves the saved one 10 tokens before its end", lambda s: s[:-10] + rng.sample(ordinary, 20))):
                    a, other = rng.sample(ordinary, n), rng.sample(ordinary, 400)
                    file = f"window-{name}-{n}-{label}.bin"
                    ask(srv, a, 1, id_slot=0)
                    saved = srv.post("/slots/0?action=save", {"filename": file})
                    ask(srv, other, 1, id_slot=0)
                    restored = srv.post("/slots/0?action=restore", {"filename": file})
                    b = next_of(a)
                    got, kept, _ = ask(srv, b, id_slot=0)
                    bad = slot_file_faults(saved, restored, n)
                    if label != "cut" and not kept:
                        bad.append("no token came back from the file")
                    judge(f"window.restore.{name}.{n}.{label}", f"a prompt of {n} tokens saved and restored, then {title}", b, got, bad=bad, note=f"{kept} of {len(b)} tokens reused",
                          idle="" if kept else "the engine took nothing from the restored slot, so nothing of its state was tested", request={"first": a, "second": other, "third": b, "n_saved": saved.get("n_saved")})

    def kept_state(name, args, way, labels):
        """A prompt of 140 tokens with a first reply, another prompt, and then a third request that goes back into the first:
        "regenerate", an edited question, a new branch of a chat. The state kept of the first request ends after its reply.
        The third request starts earlier, and its windowed layers look 31 places back from there.

        With --swa-full llama.cpp b13642 keeps only the cells that the state's own end sees, and takes the state up as if it
        were whole. `W.explain_kept` tells that fault from any other by the tokens of the reply."""
        from .suite import slot_file_faults
        rng = random.Random(20270102)
        folder = os.path.join(run.work_dir, "slots")
        os.makedirs(folder, exist_ok=True)
        if way == "file":                          # as in restore(): nothing may come back from memory
            args += ("--slot-save-path", folder + os.sep, "--cache-ram", "0")
        source = "the slot's file" if way == "file" else "the prompt cache"
        cases = {   # label: (tokens of the first reply, is there a prompt in between, the third prompt, what it is)
            "again": (20, True, lambda a, one, new: a, f"the same prompt after a reply of 20 tokens and another prompt, from {source}"),
            "branch": (1, True, lambda a, one, new: a[:120] + new, f"a prompt that leaves the first one after 120 of its 140 tokens, from {source}"),
            "one-token": (1, True, lambda a, one, new: a, f"the same prompt after a reply of one token and another prompt, from {source}"),
            "whole-window": (W.WINDOW, True, lambda a, one, new: a, "the same prompt after a reply as long as the window: the kept state is whole, or is not used"),
            "in-a-row": (20, False, lambda a, one, new: a, "the same prompt after a reply of 20 tokens, with nothing in between"),
            "continue": (20, True, lambda a, one, new: a + one + new, f"a prompt that goes on from the first reply after another prompt, from {source}"),
            "uncached": (20, True, lambda a, one, new: a, "the same prompt with cache_prompt off: it is read again as a whole"),
        }
        with run.server("window", slots=1, ctx=4096, args=args, tag=f"-{name}-{way}") as srv:
            for label in labels:
                n_first, between, third, title = cases[label]
                tokens = rng.sample(ordinary, 140 + 60 + 9)
                a, other, new = tokens[:140], tokens[140:200], tokens[200:]
                bad, steps = [], [{"prompt": a, "n_predict": n_first}]
                one, _, _ = ask(srv, a, n_first)
                if one != W.expect(meta, a, n_first, cycle):
                    bad.append(f"first request: {W.explain(meta, a, one, cycle)}")
                held = len(a) + n_first - 1                    # the last token of a reply is not evaluated
                file = {"filename": f"window-{name}-{label}.bin"}
                if way == "file":
                    saved = srv.post("/slots/0?action=save", file)
                if between:
                    ask(srv, other, 1)
                    steps.append({"prompt": other, "n_predict": 1})
                if way == "file":
                    bad += slot_file_faults(saved, srv.post("/slots/0?action=restore", file), held)
                b, cached = third(a, one, new), label != "uncached"
                got, reused, _ = ask(srv, b, cache_prompt=cached)
                steps.append({"prompt": b, "n_predict": enough(b), "cache_prompt": cached})
                want = W.expect(meta, b, enough(b), cycle)
                if got != want:
                    bad.append(W.explain_kept(meta, b, got, cycle, reused=reused or 0, held=held) if len(got) == len(want)
                               else f"{len(got)} tokens, {len(want)} were asked for")
                if not cached and reused:
                    bad.append(f"{reused} tokens were reused with cache_prompt off")
                idle = "" if reused or label in ("whole-window", "uncached") else "the engine took nothing from the kept state, so nothing of it was tested"
                run.judge(f"window.{name}.{way}.{label}", title, bad, note=f"{reused} of {len(b)} tokens reused", idle=idle, expected=want, observed=got, request=steps)

    def two_slots(name, args):
        rng = random.Random(20270101)
        jobs = [rng.sample(ordinary, n) for n in (315, 33, 20, 700, 32, 900, 450, 107)]       # shared starts: see window.branch
        with run.server("window", slots=2, ctx=2048, args=args, tag="-slots-" + name) as srv:
            def one(ctx):
                got, _, _ = ask(srv, ctx, full)
                return "" if got == W.expect(meta, ctx, full, cycle) else f"prompt of {len(ctx)} tokens: {W.explain(meta, ctx, got, cycle)}"
            wrong = []
            for _ in range(2):
                with cf.ThreadPoolExecutor(2) as ex:
                    wrong += [w for w in ex.map(one, jobs) if w]
        run.judge(f"window.slots.{name}", f"{2 * len(jobs)} requests over two slots, two at a time, each read back their own prompt", wrong,
                  expected="0 wrong", observed=f"{len(wrong)} wrong", request={"prompts": jobs, "n_predict": full, "temperature": 0.0, "arguments": list(args)})

    def by_id(srv, name, messages, want_text, ctx, title):
        try:
            text = srv.post("/apply-template", {"messages": messages})["prompt"]
        except HttpError as e:
            if e.status not in (404, 501):
                raise
            run.record(f"window.prompt.{name}", title, "info", note="this build has no /apply-template")
            return
        # llama.cpp takes the start token off the text and puts it back when it tokenizes; the ids show both
        bos = fam.decode([fam.bos]) if fam.bos is not None else ""
        body = body_of([], period, cache_prompt=False) | {"prompt": text}
        got = srv.post("/completion", body)["tokens"]
        judge(f"window.prompt.{name}", title + ", by token id", ctx, got, period, request=body,
              bad=[] if text in (want_text, want_text.removeprefix(bos)) else ["the rendered text differs from the reference"])

    def chat():
        with run.server("window", slots=1, ctx=4096, tag="-chat") as srv:
            for name, words in (("short", 5), ("long", 150)):
                messages = [{"role": "user", "content": " ".join(WORDS[i * 7 % 26] + str(i) for i in range(words))}]
                want_text = render(fam, messages)
                ctx = fam.encode(want_text)
                title = f"a chat prompt of {len(ctx)} tokens is read back from {meta['delay']} places back"
                if run.profile.native:             # by token id, before any reply parser: the server's own rendering, sent as text
                    by_id(srv, name, messages, want_text, ctx, title)
                if fam.strict_replies:
                    run.record(f"window.chat.{name}", title, "info",
                               note="not applicable: in this family's reply format a prompt read back is not a valid reply")
                    continue
                body = {"messages": messages, "max_tokens": period, "temperature": 0.0}
                view = message_view(srv.chat(body)["choices"][0])
                got, want = view["reasoning_content"] + view["content"], fam.decode(W.expect(meta, ctx, period, cycle))
                run.judge(f"window.chat.{name}", title,
                          [] if got.strip() == want.strip() else ["the reply differs"], expected=want, observed=got, request=body)

    todo = [("window.chat", "chat", chat)]
    if run.profile.native:
        todo = [("window.length", "prompt lengths", lengths),
                ("window.reuse.default", "prompt cache", lambda: reuse("default", (), 40)),
                ("window.reuse.small", "prompt cache, small batches", lambda: reuse("small", SMALL, 40)),
                ("window.reuse.long", "prompt cache after a long reply", lambda: reuse("long", SMALL, 300)),
                ("window.branch", "a shared start", branch),
                ("window.shift.all", "context shift", lambda: shift("all", "800 tokens in a context of 512: the reply survives the context shifts", 0)),
                ("window.shift.keep", "context shift", lambda: shift("keep", "the same when the first 20 tokens are kept at each shift", 20)),
                ("window.shift.refused", "no context shift", full_context),
                ("window.restore.default", "slot save and restore", lambda: restore("default", ())),
                ("window.restore.small", "slot save and restore, small batches", lambda: restore("small", SMALL)),
                ("window.swa-full.ram", "kept states, full-size cache", lambda: kept_state(
                    "swa-full", ("--swa-full",), "ram", ("again", "branch", "one-token", "whole-window", "in-a-row", "continue", "uncached"))),
                ("window.swa-full.file", "kept states, full-size cache", lambda: kept_state("swa-full", ("--swa-full",), "file", ("again", "one-token"))),
                ("window.swa-default.ram", "kept states", lambda: kept_state("swa-default", (), "ram", ("again",))),
                ("window.swa-default.file", "kept states", lambda: kept_state("swa-default", (), "file", ("again",))),
                ("window.slots.split", "two slots", lambda: two_slots("split", ("--no-kv-unified",))),
                ("window.slots.unified", "two slots in one cache, small batches", lambda: two_slots("unified", ("--kv-unified",) + SMALL)),
                *todo]
    with cf.ThreadPoolExecutor(max(1, min(run.width, len(todo)))) as ex:      # each has a server of its own
        list(ex.map(lambda t: run.attempt(*t), todo))
