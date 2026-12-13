"""Local proxy: records, replays, or forks an agent's model and tool calls."""
from __future__ import annotations

import http.client
import json
import os
import ssl
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import wire
from .trace import Trace, canonical, redact, request_key

DEFAULT_UPSTREAMS = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com"}
HOP_HEADERS = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding",
               "keep-alive", "proxy-connection", "te", "upgrade"}


def upstreams_from_env() -> dict:
    anthropic = os.environ.get("AGENT_BISECT_UPSTREAM_ANTHROPIC") \
        or os.environ.get("ANTHROPIC_BASE_URL") or DEFAULT_UPSTREAMS["anthropic"]
    openai = os.environ.get("AGENT_BISECT_UPSTREAM_OPENAI") \
        or os.environ.get("OPENAI_BASE_URL") or DEFAULT_UPSTREAMS["openai"]
    openai = openai.rstrip("/")
    return {"anthropic": anthropic.rstrip("/"),
            "openai": openai[:-3] if openai.endswith("/v1") else openai}


def upstream_for(path: str, headers: dict, upstreams: dict) -> str:
    lowered = {k.lower() for k in headers}
    anthropic = "/messages" in path or "anthropic-version" in lowered or "x-api-key" in lowered
    return upstreams["anthropic" if anthropic else "openai"] + path


def open_upstream(method: str, url: str, headers: dict, body: bytes | None, timeout: float = 600):
    """Return (connection, response). Honours HTTP(S)_PROXY and NO_PROXY."""
    parts = urllib.parse.urlsplit(url)
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    proxy = urllib.request.getproxies().get(parts.scheme)
    if proxy and urllib.request.proxy_bypass(parts.hostname or ""):
        proxy = None
    if parts.scheme == "https":
        context = ssl.create_default_context()
        if proxy:
            p = urllib.parse.urlsplit(proxy)
            conn = http.client.HTTPSConnection(p.hostname, p.port, timeout=timeout, context=context)
            conn.set_tunnel(parts.hostname, parts.port or 443)
        else:
            conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout,
                                               context=context)
    elif proxy:
        p = urllib.parse.urlsplit(proxy)
        conn = http.client.HTTPConnection(p.hostname, p.port, timeout=timeout)
        target = url
    else:
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    conn.request(method, target, body=body, headers=headers)
    return conn, conn.getresponse()


class Session:
    """State for one agent run.

    mode 'record': forward everything, execute every tool.
    mode 'replay': answer only from `source`; nothing leaves the machine.
    mode 'fork'  : replay until model step `fork_at`, then go live with `rewrite`.
    mode 'trial' : go live from the first call with `rewrite`; tools never execute
                   unless tool_policy is 'live'.
    """

    def __init__(self, mode: str, source: Trace | None = None, upstreams: dict | None = None,
                 rewrite=None, fork_at: int = 1, tool_policy: str = "block",
                 ignore: list[str] | None = None, loose: bool = False):
        if mode not in ("record", "replay", "fork", "trial"):
            raise ValueError(mode)
        if mode != "record" and source is None:
            raise ValueError(f"{mode} needs a source trace")
        self.mode, self.source, self.rewrite = mode, source, rewrite
        self.upstreams = upstreams or upstreams_from_env()
        self.fork_at, self.tool_policy = fork_at, tool_policy
        self.ignore, self.loose = ignore or [], loose
        self.trace = Trace(meta={"mode": mode})
        self.problems: list[str] = []
        self.upstream_error: str | None = None  # set until a later call succeeds
        self.blocked = 0
        self.live_model_calls = 0
        self.forked = mode == "trial"
        self.lock = threading.RLock()
        self._used: set[int] = set()
        self._tickets: dict[str, tuple] = {}
        self._model_index = 0

    # -- model calls ----------------------------------------------------

    def _match(self, path: str, body) -> dict | None:
        key = request_key(path, body, self.ignore)
        pending = [e for e in self.source.events
                   if e["kind"] in ("model", "http") and e["seq"] not in self._used]
        for ev in pending:
            if request_key(ev["path"], ev["request"], self.ignore) == key:
                self._used.add(ev["seq"])
                return ev
        if self.loose:
            for ev in pending:
                if ev["path"].split("?")[0] == path.split("?")[0]:
                    self._used.add(ev["seq"])
                    self.problems.append(f"loose match for step {ev['seq']}: request differs")
                    return ev
        return None

    def plan(self, path: str, body):
        """Decide how to answer a POST: ('replay', event) | ('live', body) | ('fail', msg)."""
        is_model = wire.api_of(path) is not None
        with self.lock:
            if is_model:
                self._model_index += 1
                if self.mode == "fork" and self._model_index >= self.fork_at:
                    self.forked = True
            if self.mode == "record":
                return "live", body
            if self.mode == "replay" or (self.mode == "fork" and not self.forked):
                ev = self._match(path, body)
                if ev:
                    return "replay", ev
                msg = (f"no recorded response for {path} (model call #{self._model_index}); "
                       "the agent's request differs from the recording")
                self.problems.append(msg)
                return "fail", msg
            if is_model and self.rewrite and isinstance(body, dict):
                body = self.rewrite(path, body)
            return "live", body

    def record_call(self, path, body, status, content_type, response: str, seconds: float):
        with self.lock:
            kind = "model" if wire.api_of(path) else "http"
            self.trace.add({"kind": kind, "path": path, "request": body, "status": status,
                            "content_type": content_type, "response": response,
                            "seconds": round(seconds, 3)})

    # -- tool calls -------------------------------------------------------

    def _recorded_tool(self, name, args, consume=True):
        if not self.source:
            return None
        key = canonical(redact(args))
        hits = [e for e in self.source.tool_events
                if e["name"] == name and canonical(e["args"]) == key]
        if not hits:
            return None
        fresh = [e for e in hits if e["seq"] not in self._used]
        if not fresh and self.mode == "replay":
            return None  # called more often than recorded: a real divergence
        ev = (fresh or hits[-1:])[0]
        if consume:
            self._used.add(ev["seq"])
        return ev

    def tool_begin(self, name: str, args: dict) -> dict:
        with self.lock:
            if self.mode != "record":
                ev = self._recorded_tool(name, args)
                if ev:
                    self.trace.add({"kind": "tool", "name": name, "args": args,
                                    "result": ev["result"], "is_error": ev["is_error"],
                                    "source": "cassette"})
                    return {"action": "return", "result": ev["result"],
                            "is_error": ev["is_error"]}
                may_execute = self.tool_policy == "live" and self.forked
                if not may_execute:
                    reason = (f"agent-bisect blocked {name}({canonical(args)}): no recorded result "
                              "and live tool execution is off")
                    self.problems.append(reason)
                    self.blocked += 1
                    if self.tool_policy == "stub" and self.forked:
                        result = {"error": "tool unavailable in this sandboxed run"}
                        self.trace.add({"kind": "tool", "name": name, "args": args,
                                        "result": result, "is_error": False, "source": "stub"})
                        return {"action": "return", "result": result}
                    self.trace.add({"kind": "tool", "name": name, "args": args, "result": reason,
                                    "is_error": True, "source": "blocked"})
                    return {"action": "block", "reason": reason}
            ticket = uuid.uuid4().hex
            self._tickets[ticket] = (name, args)
            return {"action": "execute", "ticket": ticket}

    def tool_end(self, ticket: str, result, is_error: bool) -> None:
        with self.lock:
            name, args = self._tickets.pop(ticket)
            self.trace.add({"kind": "tool", "name": name, "args": args, "result": result,
                            "is_error": is_error, "source": "live"})

    def unconsumed(self) -> int:
        if not self.source:
            return 0
        return sum(1 for e in self.source.events
                   if e["kind"] == "model" and e["seq"] not in self._used)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # close-delimited bodies keep streaming simple

    def log_message(self, *args):
        pass

    @property
    def session(self) -> Session:
        return self.server.session

    def _send(self, status: int, content_type: str, body: bytes, extra: dict | None = None):
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict, extra: dict | None = None):
        self._send(status, "application/json", json.dumps(payload).encode(), extra)

    def _local_only(self) -> bool:
        host = (self.headers.get("host") or "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost"):
            return True
        self._json(403, {"error": "agent-bisect only serves localhost"})
        return False

    def do_GET(self):
        if not self._local_only():
            return
        if self.session.mode == "replay":
            return self._json(404, {"error": "GET requests are not recorded"})
        self._forward("GET", None, None)

    def do_POST(self):
        if not self._local_only():
            return
        raw = self.rfile.read(int(self.headers.get("content-length") or 0))
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            return self._json(400, {"error": "agent-bisect expects JSON request bodies"})
        if self.path.startswith("/_ab/"):
            if self.headers.get("content-type", "").split(";")[0] != "application/json":
                return self._json(415, {"error": "json only"})
            if self.path == "/_ab/tool/begin":
                return self._json(200, self.session.tool_begin(body["name"], body["args"]))
            if self.path == "/_ab/tool/end":
                self.session.tool_end(body["ticket"], body["result"], body["is_error"])
                return self._json(200, {})
            return self._json(404, {"error": "unknown control path"})

        action, payload = self.session.plan(self.path, body)
        if action == "fail":
            # x-should-retry stops the official SDKs from retrying a deterministic miss.
            return self._json(409, {"type": "error", "error": {
                "type": "agent_bisect_divergence", "message": payload}},
                {"x-should-retry": "false"})
        if action == "replay":
            ev = payload
            self.session.record_call(self.path, body, ev["status"], ev["content_type"],
                                     ev["response"], 0.0)
            return self._send(ev["status"], ev["content_type"], ev["response"].encode())
        self._forward("POST", payload, payload)

    def _forward(self, method: str, body, record):
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_HEADERS}
        headers["accept-encoding"] = "identity"
        data = None if body is None else json.dumps(body).encode()
        url = upstream_for(self.path, headers, self.session.upstreams)
        started = time.time()
        try:
            conn, resp = open_upstream(method, url, headers, data)
        except OSError as exc:
            self.session.upstream_error = f"upstream unreachable: {exc}"
            self.session.problems.append(self.session.upstream_error)
            return self._json(502, {"error": f"agent-bisect could not reach upstream: {exc}"})
        chunks, complete = [], False
        content_type = resp.getheader("content-type", "application/json")
        try:
            self.send_response(resp.status)
            for key, value in resp.getheaders():
                if key.lower() not in HOP_HEADERS | {"date", "server"}:
                    self.send_header(key, value)
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    complete = True
                    break
                chunks.append(chunk)
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException) as exc:
            self.session.problems.append(f"response interrupted: {exc}")
        finally:
            conn.close()
            if record is not None:
                if wire.api_of(self.path):
                    self.session.live_model_calls += 1
                # Failed and truncated calls are not kept: retries would corrupt replay.
                if complete and resp.status < 400:
                    self.session.upstream_error = None
                    self.session.record_call(
                        self.path, record, resp.status, content_type,
                        b"".join(chunks).decode("utf-8", "replace"), time.time() - started)
                else:
                    self.session.upstream_error = (f"{self.path} returned {resp.status}"
                                                   + ("" if complete else " (truncated)"))
                    self.session.problems.append(self.session.upstream_error + "; not recorded")


class Proxy:
    """Context manager serving one Session on a free localhost port."""

    def __init__(self, session: Session, port: int = 0):
        self.server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        # Join handler threads on close, so a streamed call is saved even if the agent
        # exits as soon as it has read the final event.
        self.server.daemon_threads = False
        self.server.session = session
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def env(self) -> dict:
        env = dict(os.environ)
        env.update(ANTHROPIC_BASE_URL=self.url, OPENAI_BASE_URL=self.url + "/v1",
                   OPENAI_API_BASE=self.url + "/v1", AGENT_BISECT_URL=self.url)
        for key in ("NO_PROXY", "no_proxy"):
            env[key] = ",".join(filter(None, [env.get(key), "127.0.0.1,localhost"]))
        if self.server.session.mode == "replay":
            # SDKs refuse to start without a key; replay never sends it anywhere.
            env.setdefault("ANTHROPIC_API_KEY", "replay-no-key-needed")
            env.setdefault("OPENAI_API_KEY", "replay-no-key-needed")
        return env

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
