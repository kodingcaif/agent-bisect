"""Trace storage, canonical request hashing and secret redaction."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}"),
]

# Fields that vary between otherwise identical requests.
VOLATILE_KEYS = ("metadata", "user", "safety_identifier", "prompt_cache_key")


def redact(value):
    if isinstance(value, str):
        for pattern in SECRET_PATTERNS:
            value = pattern.sub("[REDACTED]", value)
        return value
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    return value


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)


def request_key(path: str, body, ignore: list[str] | None = None) -> str:
    if isinstance(body, dict):
        body = {k: v for k, v in body.items() if k not in VOLATILE_KEYS}
    text = canonical(redact(body))
    for pattern in ignore or []:
        text = re.sub(pattern, "<ignored>", text)
    return hashlib.sha256(f"{path.split('?')[0]}\n{text}".encode()).hexdigest()[:20]


@dataclass
class Trace:
    events: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def add(self, event: dict) -> dict:
        event = redact(event)
        event["seq"] = len(self.events)
        self.events.append(event)
        return event

    @property
    def model_events(self) -> list[dict]:
        """Model calls only (token counting and other POSTs are excluded)."""
        return [e for e in self.events if e["kind"] == "model"]

    @property
    def tool_events(self) -> list[dict]:
        return [e for e in self.events if e["kind"] == "tool"]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"meta": redact(self.meta), "version": 1}) + "\n")
            for event in self.events:
                fh.write(json.dumps(event, default=repr) + "\n")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        with open(path, encoding="utf-8") as fh:
            header = json.loads(fh.readline())
            if header.get("version") != 1:
                raise ValueError(f"{path}: not an agent-bisect trace")
            events = [json.loads(line) for line in fh if line.strip()]
        return cls(events=events, meta=header.get("meta", {}))
