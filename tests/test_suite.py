"""The judging code itself, without an engine: what must be called wrong is called wrong."""
import concurrent.futures as cf
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from testnzort import cli
from testnzort import suite as S
from testnzort.llamacpp import Endpoint, EngineGone, Events, HttpError, assemble_stream, message_view


def view(content="", reasoning="", calls=(), finish="stop", **kw):
    return {"content": content, "reasoning_content": reasoning, "finish_reason": finish, "faults": [],
            "tool_calls": [{"id": f"c{i}", "type": "function", "name": n, "arguments": a} for i, (n, a) in enumerate(calls)], **kw}


def test_arguments_are_compared_with_their_types():
    want = {"tool_calls": [("f", {"mode": 420, "backup": False})], "finish": "tool_calls"}
    ok = view(calls=[("f", '{"backup": false, "mode": 420}')], finish="tool_calls")
    assert S._judge(ok, want, False) == []
    for wrong in ('{"backup": 0, "mode": 420}', '{"backup": false, "mode": 420.0}', '{"backup": false, "mode": "420"}',
                  '{"backup": false, "mode": 420, "mode": 420}', '{"backup": false, "mode": NaN}', '{"backup": false'):
        assert S._judge(view(calls=[("f", wrong)], finish="tool_calls"), want, False)


def test_only_one_line_break_next_to_a_block_is_tolerated():
    for got, ok in (("Hi", True), ("Hi\n", True), ("\nHi", True), ("\n\nHi", False), ("Hi  ", False), ("Hi\n\n", False)):
        assert (S._judge(view(got), {"content": "Hi", "finish": "stop"}, False) == []) is ok
    assert S._judge(view("\n"), {"content": "", "finish": "stop"}, False)          # there was no text at all
    assert S._judge(view("Hi\n"), {"content": "Hi", "finish": "stop"}, True)
    assert S._judge(view("Hi", reasoning="\n"), {"content": "Hi", "finish": "stop"}, True)


def chunk(delta=None, finish=None, index=0, **kw):
    return {"choices": [{"index": index, "delta": delta or {}, "finish_reason": finish}], **kw}


def stream(*events, done=True):
    e = Events(events)
    e.done = done
    return e


START = chunk({"role": "assistant", "content": None})


def test_a_clean_stream_has_no_faults():
    s = assemble_stream(stream(START, chunk({"content": "a"}), chunk({"content": "b"}), chunk(finish="stop"), {"choices": [], "usage": {"x": 1}}))
    assert s["faults"] == [] and s["choices"][0]["content"] == "ab" and s["usage"] == {"x": 1}


@pytest.mark.parametrize("events,word", [
    (stream(START, chunk({"content": "a"}), chunk(finish="stop"), done=False), "[DONE]"),
    (stream(START, chunk({"content": "a"}), chunk(finish="stop"), {"error": {"code": 500}}), "error event"),
    (stream(START, chunk({"content": "a"}, "stop"), chunk({"content": "b"})), "after finish_reason"),
    (stream(START, chunk({"content": "a"})), "no finish_reason"),
    (stream(chunk({"content": "a"}), chunk(finish="stop")), "role"),
    (stream(START, chunk({"tool_calls": [{"id": "x", "type": "function", "function": {"name": "f"}}]}), chunk(finish="stop")), "no index"),
    (stream(START, chunk({"tool_calls": [{"index": 7, "id": "x", "type": "function", "function": {"name": "f"}}]}), chunk(finish="stop")), "indexes are [7]"),
    (stream(START, chunk({"tool_calls": [{"index": 0, "type": "function", "function": {"name": "f"}}]}), chunk(finish="stop")), "no id"),
    (stream(), "no choices"),
])
def test_protocol_faults_are_named(events, word):
    assert any(word in f for f in assemble_stream(events)["faults"])


def test_tool_call_ids_and_types_are_checked():
    def choice(*calls):
        return {"message": {"role": "assistant", "tool_calls": [dict(c, function={"name": "f", "arguments": "{}"}) for c in calls]}}
    assert message_view(choice({"id": "a", "type": "function"}, {"id": "b", "type": "function"}))["faults"] == []
    assert message_view(choice({"id": "a", "type": "function"}, {"id": "a", "type": "function"}))["faults"]
    assert message_view(choice({"id": "a", "type": "banana"}))["faults"]
    assert message_view(choice({"type": "function"}))["faults"]


def test_usage():
    good = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7, "prompt_tokens_details": {"cached_tokens": 4}}
    assert S.usage_faults(good, 5, 2) == []
    for change in ({"prompt_tokens": 6, "total_tokens": 8}, {"completion_tokens": 3, "total_tokens": 8}, {"total_tokens": 8}, {"prompt_tokens_details": {"cached_tokens": 6}}):
        assert S.usage_faults(dict(good, **change), 5, 2)
    assert S.usage_faults(None, 5, 2)


def result(cid, verdict, observed=None, note=""):
    return {"id": cid, "verdict": verdict, "observed": observed, "note": note}


def test_a_known_failure_excuses_only_the_failure_it_describes():
    known = {"mirror.a": {"why": "issue", "observed": "254 records"}}
    def outcome(*rs):
        return cli.compare_with_known(list(rs), known, ("mirror",))
    assert outcome(result("mirror.a", "fail", "254 records for 256"))["known"] == ["mirror.a"]
    assert outcome(result("mirror.a", "fail", "0 records for 256"))["unexpected"] == ["mirror.a"]
    assert outcome(result("mirror.a", "error", "254 records"))["unexpected"] == ["mirror.a"]
    assert outcome(result("mirror.a", "pass"))["healed"] == ["mirror.a"]
    assert outcome(result("mirror.a", "info"))["healed"] == []
    assert outcome(result("mirror.b", "pass"))["not_run"] == ["mirror.a"]
    assert cli.compare_with_known([result("dice.a", "pass")], known, ("dice",))["not_run"] == []


@pytest.fixture
def server():
    """A server that answers /slow with keep-alive lines for ever, /bad with an error and anything else with {}."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(500 if self.path == "/bad" else 200)
            self.end_headers()
            try:
                while self.path == "/slow":
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    time.sleep(0.05)
                self.wfile.write(b"{}")
            except OSError:
                pass

    httpd = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield Endpoint(f"http://127.0.0.1:{httpd.server_address[1]}")
    httpd.shutdown()


def test_a_stream_of_keep_alives_ends_at_the_deadline(server, monkeypatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")              # must not be used for a local engine
    t0 = time.time()
    with pytest.raises(EngineGone):
        server.post_stream("/slow", {}, timeout=0.5)
    assert time.time() - t0 < 3
    with pytest.raises(HttpError):
        server.post("/bad", {})
    assert server.post("/x", {}) == {}


def test_every_check_group_is_reachable_from_the_command_line():
    assert set(S.INSTRUMENTS_OF) == set(S.GROUPS)
    assert json.dumps(S.typed('{"b":1,"a":2}')) == json.dumps('{"a": 2, "b": 1}')


def test_engines_never_hold_more_threads_than_there_are_cores():
    cores, held, most, lock = S.Cores(4), [0], [0], threading.Lock()

    def engine(n):
        with cores.held(n):
            with lock:
                held[0] += n
                most[0] = max(most[0], held[0])
            time.sleep(0.005)
            with lock:
                held[0] -= n

    with cf.ThreadPoolExecutor(12) as ex:
        list(ex.map(engine, [1, 4, 2, 1, 3, 1] * 6))
    assert most[0] == 4 and cores.free == 4
    with cores.held(1), pytest.raises(RuntimeError, match="second engine"), cores.held(1):
        pass
    assert cores.free == 4


@pytest.mark.parametrize("profile, strict, chat, native", [("llama.cpp", False, True, True), ("llama.cpp", True, False, True), ("ollama", True, False, False),
                                                            ("ollama", False, True, False), ("llama-cpp-python", True, True, False)])
def test_drawn_chat_replies_only_where_digits_are_a_valid_reply(monkeypatch, tmp_path, profile, strict, chat, native):
    from types import SimpleNamespace
    logits = {str(i): -float(i + 1) for i in range(10)}
    manifest = {"instruments": {"dice": {"meta": {"faces": logits, "logits": logits, "floor": -40.0, "face_text": "0123456789"}}}}
    run = S.Run(SimpleNamespace(vocab=1000, strict_replies=strict), manifest, "", None, str(tmp_path), quiet=True, profile=profile)
    ids = []
    monkeypatch.setattr(S.Pool, "go", lambda self, *a, **k: ids.extend(t[0] for t in self.tasks))
    S.draw_checks(run)
    assert ("draw.chat.plain" in ids) == ("draw.n-choices" in ids) == ("draw.chat.seed" in ids) == chat
    assert ("draw.seed" in ids) == ("draw.plain" in ids) == native
    assert [r["id"] for r in run.results if r["verdict"] == "info"] == ([] if chat else ["draw.chat"])
