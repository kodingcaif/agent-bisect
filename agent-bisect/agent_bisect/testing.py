"""Runtime for exported regression tests."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from . import wire
from .checks import Check
from .proxy import Session
from .runners import call_model, run_agent
from .trace import Trace


def _unavailable(reason: str):
    if os.environ.get("AGENT_BISECT_REQUIRE_LIVE"):
        raise AssertionError(reason)
    import pytest
    pytest.skip(reason)


def _has_credentials(api: str) -> bool:
    names = ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "AGENT_BISECT_UPSTREAM_ANTHROPIC"] \
        if api == "anthropic" else ["OPENAI_API_KEY", "AGENT_BISECT_UPSTREAM_OPENAI"]
    return any(os.environ.get(n) for n in names)


def run_case(path: Path) -> None:
    case = json.loads(Path(path).read_text(encoding="utf-8"))
    check = Check(**case["check"])
    n, failures = case["samples"], []
    if case["mode"] == "step":
        api = wire.api_of(case["path"])
        if not _has_credentials(api):
            _unavailable(f"no {api} credentials for a live regression test")
        request = copy.deepcopy(case["request"])
        overrides = case.get("overrides", {})
        if "system_file" in overrides:  # test the prompt as it is in the repo today
            wire.set_system(api, request, Path(overrides["system_file"]).read_text(encoding="utf-8"))
        if "model" in overrides:
            request["model"] = overrides["model"]
        for _ in range(n):
            event = call_model(case["path"], request)
            failures.append(check.failures(Trace(events=[event])))
    else:
        cassette = Trace.load(Path(path).with_name(case["cassette"]))
        for _ in range(n):
            session = Session("trial", source=cassette)
            code = run_agent(session, case["command"], timeout=300, quiet=True)
            if not session.trace.model_events:
                _unavailable(f"agent made no successful model call: {session.problems[:1]}")
            failures.append(check.failures(session.trace, code))
    passed = sum(not f for f in failures)
    first = next((f for f in failures if f), [])
    assert passed / n >= case["min_pass_rate"], (
        f"{case['name']}: passed {passed}/{n}, need {case['min_pass_rate']:.0%}. "
        f"First failure: {'; '.join(first)}")
