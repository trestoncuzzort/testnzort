"""Talking to an inference engine over HTTP, and driving llama.cpp's server: start it on an instrument, use it, stop it."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid

from . import offload

# Sampler settings that switch every sampler off, so that only the ones a check names are active.
NEUTRAL = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "repeat_penalty": 1.0,
           "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0, "xtc_probability": 0.0,
           "top_n_sigma": -1.0, "mirostat": 0, "min_keep": 0, "dynatemp_range": 0.0}

REQUEST_TIMEOUT = float(os.environ.get("TESTNZORT_TIMEOUT", "300"))      # seconds for one whole request, not per read


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _lib_env(binary: str) -> dict:
    return dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(os.path.abspath(binary)) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))


def binary_version(binary: str) -> str:
    try:
        p = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30, env=_lib_env(binary))
        lines = [ln for ln in (p.stderr + p.stdout).splitlines() if ln.startswith(("version:", "built with"))]
        return " | ".join(lines) or (p.stderr + p.stdout).strip()[:200]
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e})"


class HttpError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status, self.body = status, body


class EngineGone(Exception):
    """The engine stopped, or did not finish an answer in time. Nothing more can be learned from this process."""


class Events(list):
    """The decoded server-sent events of a stream, and in `times` when each arrived. `done` says whether the closing [DONE] did."""
    done = False

    def __init__(self, *a):
        super().__init__(*a)
        self.times: list[float] = []


class Endpoint:
    """An engine that is already listening at `base`, reached by its OpenAI-style HTTP API."""
    name = "OpenAI-compatible server"
    proc = None
    answered = False                                       # has any request to generate something been answered
    when_silent = ""                                       # what is known about an engine that never answers one
    _open = staticmethod(urllib.request.build_opener(urllib.request.ProxyHandler({})).open)   # never through a proxy

    def __init__(self, base: str, model: str | None = None, headers: dict | None = None):
        self.base, self.model, self.headers = base.rstrip("/"), model, dict(headers or {})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _request(self, path: str, body: dict | None, timeout: float, on_reply):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json", **getattr(self, "headers", {})})
        deadline = time.monotonic() + timeout
        try:
            with self._open(req, timeout=timeout) as r:
                reply = on_reply(r, deadline)
            self.answered = self.answered or body is not None
            return reply
        except urllib.error.HTTPError as e:
            raise HttpError(e.code, e.read().decode("utf-8", "replace")) from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            if self.proc is not None:
                try:
                    code = self.proc.wait(timeout=2)       # a crash closes the connection a moment before the process ends
                    raise EngineGone(f"the engine exited with code {code} during a request to {path}") from None
                except subprocess.TimeoutExpired:
                    pass
            raise EngineGone(f"no complete answer from {path} within {timeout:.0f} s ({type(e).__name__}: {e})"
                             + (f". {self.when_silent}" if self.when_silent and not self.answered else "")) from None

    @staticmethod
    def _read(r, deadline) -> bytes:
        parts = []
        while True:
            part = r.read1(1 << 16)
            if not part:
                return b"".join(parts)
            parts.append(part)
            if time.monotonic() > deadline:
                raise TimeoutError("the reply did not end in time")

    def post(self, path: str, body: dict, timeout: float = REQUEST_TIMEOUT) -> dict:
        return self._request(path, body, timeout, lambda r, end: json.loads(self._read(r, end)))

    def get(self, path: str, timeout: float = 30.0) -> dict:
        return self._request(path, None, timeout, lambda r, end: json.loads(self._read(r, end)))

    def post_stream(self, path: str, body: dict, timeout: float = REQUEST_TIMEOUT) -> Events:
        """POST with stream=true; returns the decoded server-sent events in order."""
        def read(r, deadline):
            events = Events()
            for raw in r:
                if time.monotonic() > deadline:
                    raise TimeoutError("the stream did not end in time")
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    events.done = True
                    break
                events.append(json.loads(data))
                events.times.append(time.monotonic())
            return events
        return self._request(path, dict(body, stream=True), timeout, read)

    # ---- the calls the checks use ----
    def _with_model(self, body: dict) -> dict:
        model = getattr(self, "model_name", None)
        return dict(body, model=model) if model and "model" not in body else body

    def completion(self, prompt, **params) -> dict:
        return self.post("/completion", self.completion_body(prompt, **params))

    @staticmethod
    def completion_body(prompt, **params) -> dict:
        return {**NEUTRAL, "prompt": prompt, "cache_prompt": False, **params}

    def chat(self, body: dict) -> dict:
        return self.post("/v1/chat/completions", self._with_model(body))

    def chat_stream(self, body: dict) -> Events:
        return self.post_stream("/v1/chat/completions", self._with_model(body))


class LlamaServer(Endpoint):
    name = "llama.cpp server"

    def __init__(self, binary: str, model: str, *, slots: int = 4, ctx: int = 4096, args: tuple = (), jinja: bool = True,
                 log_path: str | None = None, startup_timeout: float = 180.0, gpu_layers: int | None = None, threads: int | None = None, cwd: str | None = None):
        self.binary, self.model = (os.path.abspath(p) if cwd else p for p in (binary, model))
        self.slots, self.ctx, self.cwd = slots, ctx, cwd
        self.args, self.jinja, self.log_path, self.startup_timeout = tuple(args), jinja, log_path, startup_timeout
        self.gpu_layers = int(os.environ.get("TESTNZORT_GPU_LAYERS", "0")) if gpu_layers is None else gpu_layers
        self.threads = int(os.environ.get("TESTNZORT_THREADS", "0")) or threads
        self.proc = self.command = self._log = self.offload = None

    def __enter__(self):
        for attempt in range(3):
            self.port = free_port()
            self.base = f"http://127.0.0.1:{self.port}"
            try:
                self._start()
                return self
            except BaseException as e:
                self.__exit__(None, None, None)
                taken = isinstance(e, RuntimeError) and "bind" in self._log_tail()      # another process took the port first
                if not taken or attempt == 2:
                    raise

    def _start(self):
        alias = "testnzort-" + uuid.uuid4().hex[:12]
        cmd = [self.binary, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port), "-c", str(self.ctx * self.slots),
               "-np", str(self.slots), "-ngl", str(self.gpu_layers), "--alias", alias]
        if self.jinja:
            cmd.append("--jinja")
        if self.threads:
            cmd += ["-t", str(self.threads)]
        if self.gpu_layers:
            cmd += offload.VERBOSE                         # without it the log does not say where the layers went
            if "-md" in self.args and "-ngld" not in self.args:
                cmd += ["-ngld", str(self.gpu_layers)]     # a draft model has an option of its own
        cmd += list(self.args)
        self.command = cmd
        self._log = open(self.log_path, "w") if self.log_path else subprocess.DEVNULL
        # setpriv (util-linux) makes the engine end when this process is killed; a preexec_fn is not safe with threads
        guard = ["setpriv", "--pdeathsig", "TERM"] if sys.platform == "linux" and shutil.which("setpriv") else []
        self.proc = subprocess.Popen(guard + cmd, stdout=self._log, stderr=subprocess.STDOUT, env=_lib_env(self.binary), cwd=self.cwd)
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode} while starting; see {self.log_path}")
            tail = self._log_tail()
            if "GGML_ASSERT" in tail:                      # some builds stay alive, never ready, after a failed assertion
                line = next(ln for ln in tail.splitlines() if "GGML_ASSERT" in ln)
                raise RuntimeError(f"llama-server stopped on an assertion while starting: {line.strip()[:200]}")
            try:
                with self._open(self.base + "/health", timeout=2) as r:
                    ready = r.status == 200
            except (urllib.error.URLError, http.client.HTTPException, OSError):
                ready = False
            if ready:
                served = [m.get("id") for m in self.get("/v1/models").get("data", [])]
                if alias in served and self.proc.poll() is None:
                    self._check_offload()
                    return
                raise RuntimeError(f"could not bind: the server answering on port {self.port} is not the one started here (it serves {served})")
            time.sleep(0.1)
        raise RuntimeError("llama-server did not become ready in time")

    def _check_offload(self):
        """Asked for layers on a graphics card, the server must say in its log that they are there."""
        self.offload = None
        if self.gpu_layers:
            if not self.log_path:
                raise RuntimeError("layers were asked for on a graphics card, but without a log file nothing shows that they are there")
            with open(self.log_path, encoding="utf-8", errors="replace") as f:
                self.offload = offload.read_log(f.read())
            bad = offload.faults(self.offload, self.gpu_layers, models=1 + ("-md" in self.args))
            if bad:
                raise RuntimeError(f"{'; '.join(bad)}; see {self.log_path}")

    def _log_tail(self, size: int = 20000) -> str:
        if not self.log_path or not os.path.exists(self.log_path):
            return ""
        with open(self.log_path, "rb") as f:
            f.seek(max(0, os.path.getsize(self.log_path) - size))
            return f.read().decode("utf-8", "replace")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()
        return False


# ---- the comparable part of a reply, and what is wrong with its form ---------------------------------------------

def _call_faults(calls: list[dict]) -> list[str]:
    bad = []
    ids = [c["id"] for c in calls]
    if any(not i for i in ids):
        bad.append("a tool call has no id")
    elif len(set(ids)) != len(ids):
        bad.append("two tool calls carry the same id")
    if any(c["type"] != "function" for c in calls):
        bad.append(f"tool call type is {[c['type'] for c in calls]}, not function")
    return bad


def assemble_stream(events: list[dict]) -> dict:
    """Join the deltas of a streamed chat completion into the shape of a non-streamed message, per choice index.

    `faults` lists what breaks the streaming protocol itself, whatever the text: an error event, a missing or repeated
    finish_reason, text after it, tool-call pieces without an index, no closing [DONE], and so on."""
    out: dict[int, dict] = {}
    usage, faults = None, []

    def fault(text):
        if text not in faults:
            faults.append(text)

    for ev in events:
        if "error" in ev:
            fault(f"error event: {json.dumps(ev['error'])[:200]}")
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            if "index" not in ch:
                fault("a chunk has no choice index")
            c = out.setdefault(ch.get("index", 0), {"content": "", "reasoning_content": "", "tool_calls": {}, "finish_reason": None,
                                                    "token_ids": [], "records": [], "pieces": 0, "role": None})
            d = ch.get("delta") or {}
            says = [d.get("content"), d.get("reasoning_content") or d.get("reasoning"), d.get("tool_calls")]
            if any(says):
                if c["finish_reason"]:
                    fault("text or tool calls arrive after finish_reason")
                c["pieces"] += 1
            c["role"] = c["role"] or d.get("role")
            c["content"] += says[0] or ""
            c["reasoning_content"] += says[1] or ""
            for tc in says[2] or []:
                if "index" not in tc:
                    fault("a piece of a tool call has no index")
                t = c["tool_calls"].setdefault(tc.get("index", 0), {"id": None, "type": None, "name": "", "arguments": ""})
                t["id"], t["type"] = tc.get("id") or t["id"], tc.get("type") or t["type"]
                f = tc.get("function") or {}
                t["name"] += f.get("name") or ""
                t["arguments"] += f.get("arguments") or ""
            if ch.get("logprobs") and "content" not in ch["logprobs"]:
                fault("a chunk's logprobs has no list `content`")
            for item in ((ch.get("logprobs") or {}).get("content") or []):
                c["records"].append(item)
                if "id" in item:
                    c["token_ids"].append(item["id"])
            if ch.get("finish_reason"):
                if c["finish_reason"]:
                    fault("finish_reason is sent twice")
                c["finish_reason"] = ch["finish_reason"]
    if not getattr(events, "done", True):
        fault("the stream ended without data: [DONE]")
    if not out:
        fault("the stream has no choices")
    for i, c in out.items():
        if sorted(c["tool_calls"]) != list(range(len(c["tool_calls"]))):
            fault(f"tool-call indexes are {sorted(c['tool_calls'])}")
        c["tool_calls"] = [c["tool_calls"][k] for k in sorted(c["tool_calls"])]
        for f in _call_faults(c["tool_calls"]):
            fault(f)
        if c["role"] != "assistant":
            fault(f"no delta carries the role assistant (choice {i})")
        if not c["finish_reason"]:
            fault(f"no finish_reason (choice {i})")
    return {"choices": out, "usage": usage, "faults": faults}


def message_view(choice: dict) -> dict:
    """The comparable part of a non-streamed chat choice."""
    m = choice.get("message") or {}
    calls = []
    for tc in m.get("tool_calls") or []:
        f = tc.get("function") or {}
        calls.append({"id": tc.get("id"), "type": tc.get("type"), "name": f.get("name") or "", "arguments": f.get("arguments") or ""})
    records = (choice.get("logprobs") or {}).get("content") or []
    faults = _call_faults(calls)
    if m.get("role") != "assistant":
        faults.append(f"the message's role is {m.get('role')!r}")
    return {"content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or m.get("reasoning") or "", "tool_calls": calls,
            "finish_reason": choice.get("finish_reason"), "token_ids": [r["id"] for r in records if "id" in r], "records": records, "faults": faults}
