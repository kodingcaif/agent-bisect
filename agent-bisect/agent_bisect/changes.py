"""Turn the difference between a good and a bad trace into atomic, applicable changes."""
from __future__ import annotations

import copy
import difflib
import re
from dataclasses import dataclass

from . import wire
from .trace import Trace, canonical


@dataclass(frozen=True)
class Change:
    id: str
    kind: str          # model | prompt | tool | param | input | tool_result
    label: str
    data: tuple = ()

    def __str__(self) -> str:
        return self.label


def _snapshot(trace: Trace) -> dict:
    events = trace.model_events
    if not events:
        raise ValueError("trace has no model calls")
    api = wire.api_of(events[0]["path"])
    first = events[0]["request"]
    results: dict = {}
    # Only the first agent's history: sub-agents have their own prompts and tools.
    system = wire.system_of(api, first)
    for ev in events:
        if wire.api_of(ev["path"]) == api:
            results.update(wire.tool_results(api, ev["request"]))
    for ev in trace.tool_events:
        key = wire.call_key(ev["name"], ev["args"])
        results.setdefault(key, ev["result"] if isinstance(ev["result"], str)
                           else canonical(ev["result"]))
    return {"api": api, "model": first.get("model"), "system": system,
            "tools": wire.tools_of(first), "params": wire.params_of(first),
            "input": wire.first_user_text(api, first), "results": results}


def _segments(text: str) -> list[str]:
    """Split on line and sentence ends, keeping separators so joins are lossless."""
    return [s for s in re.split(r"(?<=\n)|(?<=[.!?] )", text) if s]


def _short(text: str, limit: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Delta:
    """The changes from `good` to `bad`, applicable in any subset."""

    def __init__(self, good: Trace, bad: Trace):
        self.good, self.bad = _snapshot(good), _snapshot(bad)
        if self.good["api"] != self.bad["api"]:
            raise ValueError("good and bad runs use different APIs; cannot bisect across providers")
        self.api = self.good["api"]
        self.changes: list[Change] = []
        self._hunks: list[tuple] = []
        self._a = _segments(self.good["system"])
        self._b = _segments(self.bad["system"])
        self._find()

    def _add(self, kind: str, ident: str, label: str, *data) -> None:
        self.changes.append(Change(f"{kind}:{ident}", kind, label, data))

    def _find(self) -> None:
        g, b = self.good, self.bad
        if g["model"] != b["model"]:
            self._add("model", "model", f"model: {g['model']} -> {b['model']}")
        matcher = difflib.SequenceMatcher(a=self._a, b=self._b, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            # Pair replaced lines one to one so each edit can be tested on its own.
            paired = min(i2 - i1, j2 - j1)
            spans = [(i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(paired)]
            if i1 + paired < i2 or j1 + paired < j2:
                spans.append((i1 + paired, i2, j1 + paired, j2))
            for span in spans:
                self._add_hunk(*span)
        self._find_rest()

    def _add_hunk(self, i1, i2, j1, j2) -> None:
            index = len(self._hunks)
            self._hunks.append((i1, i2, j1, j2))
            old, new = "".join(self._a[i1:i2]), "".join(self._b[j1:j2])
            if not old:
                label = f"prompt added: '{_short(new)}'"
            elif not new:
                label = f"prompt removed: '{_short(old)}'"
            else:
                label = f"prompt changed: '{_short(old, 40)}' -> '{_short(new, 40)}'"
            self._add("prompt", str(index), label, index)

    def _find_rest(self) -> None:
        g, b = self.good, self.bad
        for name in sorted(set(g["tools"]) | set(b["tools"])):
            old, new = g["tools"].get(name), b["tools"].get(name)
            if canonical(old) == canonical(new):
                continue
            verb = "added" if old is None else "removed" if new is None else "schema changed"
            self._add("tool", name, f"tool '{name}' {verb}", name)
        for key in sorted(set(g["params"]) | set(b["params"])):
            old, new = g["params"].get(key), b["params"].get(key)
            if canonical(old) != canonical(new):
                self._add("param", key, f"param {key}: {old!r} -> {new!r}", key)
        if g["input"] != b["input"]:
            self._add("input", "user", f"user input changed: '{_short(b['input'])}'")
        for key in sorted(set(g["results"]) & set(b["results"])):
            if canonical(g["results"][key]) != canonical(b["results"][key]):
                self._add("tool_result", key, f"tool result changed for {_short(key)}", key)

    def system(self, selected: set[str]) -> str:
        out, pos = [], 0
        for index, (i1, i2, j1, j2) in enumerate(self._hunks):
            out += self._a[pos:i1]
            out += self._b[j1:j2] if f"prompt:{index}" in selected else self._a[i1:i2]
            pos = i2
        return "".join(out + self._a[pos:])

    def apply(self, path: str, request: dict, selected: set[str]) -> dict:
        """Rewrite a request to the configuration `good + selected changes`.

        Settings that differ between the two runs are overwritten, whatever the
        agent code currently sends. Requests from other agents are left alone.
        """
        if wire.api_of(path) != self.api:
            return request
        g, b = self.good, self.bad
        req = copy.deepcopy(request)
        current_system = wire.system_of(self.api, req)
        primary = max(difflib.SequenceMatcher(None, current_system, s, autojunk=False).ratio()
                      for s in (g["system"], b["system"])) >= 0.5 \
            or current_system in (g["system"], b["system"])
        if primary:
            if g["model"] != b["model"] and req.get("model") in (g["model"], b["model"]):
                req["model"] = b["model"] if "model:model" in selected else g["model"]
            if self._hunks:
                wire.set_system(self.api, req, self.system(selected))
            tools = wire.tools_of(req)
            touched = False
            for change in (c for c in self.changes if c.kind == "tool"):
                name = change.data[0]
                source = b if change.id in selected else g
                touched = True
                if name in source["tools"]:
                    tools[name] = copy.deepcopy(source["tools"][name])
                else:
                    tools.pop(name, None)
            if touched:
                req["tools"] = list(tools.values())
                if not req["tools"]:
                    del req["tools"]
            for change in (c for c in self.changes if c.kind == "param"):
                key = change.data[0]
                source = b if change.id in selected else g
                if key in source["params"]:
                    req[key] = copy.deepcopy(source["params"][key])
                else:
                    req.pop(key, None)
            if g["input"] != b["input"] and \
                    wire.first_user_text(self.api, req) in (g["input"], b["input"]):
                wire.set_first_user_text(self.api, req,
                                         (b if "input:user" in selected else g)["input"])
        results = self.result_overrides(selected)
        if results:
            wire.set_tool_results(self.api, req, results)
        return req

    def result_overrides(self, selected: set[str]) -> dict:
        out = {}
        for change in (c for c in self.changes if c.kind == "tool_result"):
            key = change.data[0]
            out[key] = (self.bad if change.id in selected else self.good)["results"][key]
        return out
