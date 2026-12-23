"""Driving llama.cpp's server: start it on an instrument, talk to it, stop it."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request

# Sampler settings that switch every sampler off, so that only the ones a check names are active.
NEUTRAL = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0, "repeat_penalty": 1.0,
           "presence_penalty": 0.0, "frequency_penalty": 0.0, "dry_multiplier": 0.0, "xtc_probability": 0.0,
           "top_n_sigma": -1.0, "mirostat": 0}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def binary_version(binary: str) -> str:
    env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(os.path.abspath(binary)) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
    try:
        p = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30, env=env)
        lines = [ln for ln in (p.stderr + p.stdout).splitlines() if ln.startswith(("version:", "built with"))]
        return " | ".join(lines) or (p.stderr + p.stdout).strip()[:200]
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e})"


class HttpError(Exception):
    def __init__(self, status, body):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status, self.body = status, body


class LlamaServer:
    name = "llama.cpp server"

    def __init__(self, binary: str, model: str, *, slots: int = 4, ctx: int = 4096, args: tuple = (), jinja: bool = True,
                 log_path: str | None = None, startup_timeout: float = 180.0):
        self.binary, self.model, self.slots, self.ctx = binary, model, slots, ctx
        self.args, self.jinja, self.log_path, self.startup_timeout = tuple(args), jinja, log_path, startup_timeout
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = None
        self.command = None

    def __enter__(self):
        cmd = [self.binary, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port), "-c", str(self.ctx * self.slots),
               "-np", str(self.slots), "-ngl", "0"]
        if self.jinja:
            cmd.append("--jinja")
        if os.environ.get("TESTNZORT_THREADS"):
            cmd += ["-t", os.environ["TESTNZORT_THREADS"]]
        cmd += list(self.args)
        self.command = cmd
        env = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(os.path.abspath(self.binary)) + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
        self._log = open(self.log_path, "w") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, env=env)
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode} while starting; see {self.log_path}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except (urllib.error.URLError, ConnectionError, OSError):
                pass
            time.sleep(0.2)
        self.__exit__(None, None, None)
        raise RuntimeError("llama-server did not become ready in time")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.log_path and self._log is not subprocess.DEVNULL:
            self._log.close()
        return False

    # ---- plain HTTP ----
    def post(self, path: str, body: dict, timeout: float = 600.0) -> dict:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise HttpError(e.code, e.read().decode("utf-8", "replace")) from None

    def get(self, path: str, timeout: float = 30.0) -> dict:
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read())

    def post_stream(self, path: str, body: dict, timeout: float = 600.0) -> list[dict]:
        """POST with stream=true; returns the decoded server-sent events in order."""
        req = urllib.request.Request(self.base + path, data=json.dumps(dict(body, stream=True)).encode(),
                                     headers={"Content-Type": "application/json"})
        events = []
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for raw in r:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    events.append(json.loads(data))
        except urllib.error.HTTPError as e:
            raise HttpError(e.code, e.read().decode("utf-8", "replace")) from None
        return events

    # ---- the calls the checks use ----
    def completion(self, prompt, **params) -> dict:
        body = dict(NEUTRAL, prompt=prompt, cache_prompt=False)
        body.update(params)
        return self.post("/completion", body)

    def chat(self, body: dict) -> dict:
        return self.post("/v1/chat/completions", body)

    def chat_stream(self, body: dict) -> list[dict]:
        return self.post_stream("/v1/chat/completions", body)


def assemble_stream(events: list[dict]) -> dict:
    """Join the deltas of a streamed chat completion into the shape of a non-streamed message, per choice index."""
    out: dict[int, dict] = {}
    usage = None
    for ev in events:
        usage = ev.get("usage") or usage
        for ch in ev.get("choices", []):
            c = out.setdefault(ch.get("index", 0), {"content": "", "reasoning_content": "", "tool_calls": {}, "finish_reason": None,
                                                    "token_ids": []})
            d = ch.get("delta") or {}
            if d.get("content"):
                c["content"] += d["content"]
            if d.get("reasoning_content"):
                c["reasoning_content"] += d["reasoning_content"]
            for tc in d.get("tool_calls") or []:
                t = c["tool_calls"].setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                t["id"] = tc.get("id") or t["id"]
                f = tc.get("function") or {}
                t["name"] += f.get("name") or ""
                t["arguments"] += f.get("arguments") or ""
            for item in ((ch.get("logprobs") or {}).get("content") or []):
                if "id" in item:
                    c["token_ids"].append(item["id"])
            if ch.get("finish_reason"):
                c["finish_reason"] = ch["finish_reason"]
    for c in out.values():
        c["tool_calls"] = [c["tool_calls"][i] for i in sorted(c["tool_calls"])]
    return {"choices": out, "usage": usage}


def message_view(choice: dict) -> dict:
    """The comparable part of a non-streamed chat choice."""
    m = choice.get("message") or {}
    calls = []
    for tc in m.get("tool_calls") or []:
        f = tc.get("function") or {}
        calls.append({"id": tc.get("id"), "name": f.get("name") or "", "arguments": f.get("arguments") or ""})
    ids = [item["id"] for item in ((choice.get("logprobs") or {}).get("content") or []) if "id" in item]
    return {"content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or "", "tool_calls": calls,
            "finish_reason": choice.get("finish_reason"), "token_ids": ids}
