"""Two ways to sample a configuration: one model step, or the whole agent."""
from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from . import wire
from .checks import Check, signature
from .proxy import Proxy, Session, open_upstream, upstream_for, upstreams_from_env
from .trace import Trace


class TrialError(RuntimeError):
    """A trial could not be run. This is never counted as an agent failure."""


def auth_headers(api: str) -> dict:
    headers = {"content-type": "application/json", "accept-encoding": "identity"}
    if api == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        headers["anthropic-version"] = "2023-06-01"
        if key:
            headers["x-api-key"] = key
        elif os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            headers["authorization"] = "Bearer " + os.environ["ANTHROPIC_AUTH_TOKEN"]
        if os.environ.get("AGENT_BISECT_ANTHROPIC_BETA"):
            headers["anthropic-beta"] = os.environ["AGENT_BISECT_ANTHROPIC_BETA"]
    elif os.environ.get("OPENAI_API_KEY"):
        headers["authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    return headers


def call_model(path: str, request: dict, upstreams: dict | None = None) -> dict:
    """Send one non-streaming model request; return a recorded-style model event."""
    api = wire.api_of(path)
    request = {k: v for k, v in request.items() if k not in ("stream", "stream_options")}
    headers = auth_headers(api)
    url = upstream_for(path, headers, upstreams or upstreams_from_env())
    for attempt in range(4):
        try:
            conn, resp = open_upstream("POST", url, headers, json.dumps(request).encode())
            body = resp.read().decode("utf-8", "replace")
            conn.close()
        except OSError as exc:
            status, body = 0, str(exc)
        else:
            status = resp.status
            if status < 400:
                return {"kind": "model", "path": path, "request": request, "status": status,
                        "content_type": "application/json", "response": body}
        if status not in (0, 408, 409, 429) and status < 500:
            break
        if attempt < 3:
            time.sleep(2 ** attempt)
    raise TrialError(f"model call failed (HTTP {status}): {body[:300]}")


class StepRunner:
    """Resample a single model call. Executes no tools and needs no agent code."""

    def __init__(self, delta, good: Trace, step: int, check: Check, workers: int = 4):
        self.delta, self.check, self.workers = delta, check, workers
        self.event = good.model_events[step - 1]
        self.calls = 0

    def sample(self, selected: set[str], n: int) -> list[bool]:
        request = self.delta.apply(self.event["path"], self.event["request"], selected)

        def one(_):
            ev = call_model(self.event["path"], request)
            return bool(self.check.failures(Trace(events=[ev])))

        self.calls += n
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(one, range(n)))


def run_agent(session: Session, command: list[str], timeout: float, quiet: bool = False):
    """Run the agent command against a proxy for `session`; return its exit code."""
    with Proxy(session) as proxy:
        sink = subprocess.DEVNULL if quiet else None
        try:
            return subprocess.run(command, env=proxy.env(), timeout=timeout,
                                  stdout=sink, stderr=sink).returncode
        except FileNotFoundError as exc:
            raise TrialError(f"cannot run agent: {exc}") from exc
        except subprocess.TimeoutExpired:
            return 124


class RunRunner:
    """Run the whole agent per trial, with the proxy rewriting its requests.

    Tools are answered from both recordings and are never executed unless
    tool_policy='live'.
    """

    def __init__(self, delta, good: Trace, bad: Trace, command: list[str], check: Check,
                 timeout: float = 300, tool_policy: str = "block"):
        self.delta, self.check, self.command = delta, check, command
        self.timeout, self.tool_policy = timeout, tool_policy
        self.good, self.bad = good, bad
        self.calls = 0
        self.trials = 0
        self.blocked_trials = 0

    def cassette(self, selected: set[str]) -> Trace:
        """Recorded tool results for one configuration.

        Good results first, except for calls whose drifted (bad) result is selected.
        Calls seen only in the bad run stay answerable.
        """
        drifted = set(self.delta.result_overrides(set()))
        use_bad = {c.data[0] for c in self.delta.changes
                   if c.kind == "tool_result" and c.id in selected}

        def key(e):
            return wire.call_key(e["name"], e["args"])

        good = [e for e in self.good.tool_events if key(e) not in use_bad]
        bad = [e for e in self.bad.tool_events
               if key(e) in use_bad or key(e) not in drifted]
        return Trace(events=[dict(e, seq=i) for i, e in enumerate(good + bad)])

    def sample(self, selected: set[str], n: int) -> list[bool]:
        results = []
        for _ in range(n):  # sequential: agents often share files or ports
            session = Session(
                "trial", source=self.cassette(selected), tool_policy=self.tool_policy,
                rewrite=lambda p, r: self.delta.apply(p, r, selected))
            code = run_agent(session, self.command, self.timeout, quiet=True)
            self.calls += session.live_model_calls
            if session.upstream_error or not session.trace.model_events:
                raise TrialError("trial did not complete: " + (
                    session.upstream_error
                    or f"agent made no model calls through the proxy (exit {code})"))
            self.trials += 1
            self.blocked_trials += bool(session.blocked)
            results.append(bool(self.check.failures(session.trace, code)))
        return results
