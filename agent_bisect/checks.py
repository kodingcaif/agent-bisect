"""Deciding whether a run (or a single model step) passed."""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field

from . import wire
from .trace import Trace, canonical


def calls_and_text(trace: Trace) -> tuple[list[dict], str]:
    """Tool calls the model asked for and all text it produced, in order."""
    calls, text = [], []
    for ev in trace.model_events:
        out = wire.parsed(ev)
        calls += out["calls"]
        text.append(out["text"])
    return calls, "\n".join(text)


def signature(calls: list[dict], with_args: bool = False) -> list:
    return [[c["name"], canonical(c["args"]) if with_args else None] for c in calls]


@dataclass
class Check:
    """All given conditions must hold."""

    expect_tools: list[str] = field(default_factory=list)
    forbid_tools: list[str] = field(default_factory=list)
    expect_text: list[str] = field(default_factory=list)
    forbid_text: list[str] = field(default_factory=list)
    same_calls_as: list | None = None
    match_args: bool = False
    command: str | None = None

    def is_empty(self) -> bool:
        return not (self.expect_tools or self.forbid_tools or self.expect_text
                    or self.forbid_text or self.command or self.same_calls_as is not None)

    def failures(self, trace: Trace, exit_code: int | None = None) -> list[str]:
        calls, text = calls_and_text(trace)
        names = [c["name"] for c in calls]
        out = [f"expected a call to {t}" for t in self.expect_tools if t not in names]
        out += [f"forbidden call to {t}" for t in self.forbid_tools if t in names]
        out += [f"text does not match /{p}/" for p in self.expect_text if not re.search(p, text)]
        out += [f"text matches forbidden /{p}/" for p in self.forbid_text if re.search(p, text)]
        if self.same_calls_as is not None:
            got = signature(calls, self.match_args)
            if got != self.same_calls_as:
                out.append(f"tool calls {names} differ from the good run "
                           f"{[c[0] for c in self.same_calls_as]}")
        if self.command:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "run.trace")
                trace.save(path)
                env = dict(os.environ, AGENT_BISECT_TRACE=path,
                           AGENT_BISECT_EXIT_CODE="" if exit_code is None else str(exit_code))
                code = subprocess.run(self.command, shell=True, env=env).returncode
            if code != 0:
                out.append(f"check command exited {code}")
        elif exit_code not in (None, 0):
            out.append(f"agent exited {exit_code}")
        return out

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v not in (None, [], False)}
