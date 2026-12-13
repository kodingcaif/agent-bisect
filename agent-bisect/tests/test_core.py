import json
import random

import pytest

from agent_bisect import wire
from agent_bisect.bisect import bisect
from agent_bisect.changes import Delta
from agent_bisect.checks import Check
from agent_bisect.stats import ddmin, fisher_greater
from agent_bisect.trace import Trace, redact


def sse(*events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events)


def test_anthropic_stream():
    body = sse(
        {"type": "message_start", "message": {"model": "m"}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "name": "f"}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": '{"a":'}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "input_json_delta", "partial_json": "1}"}})
    assert wire.parse_response("anthropic", body)["calls"] == [{"name": "f", "args": {"a": 1}}]


def test_openai_chat_stream():
    body = sse(
        {"model": "m", "choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "f", "arguments": '{"a"'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ":1}"}}]}}]},
    ) + "data: [DONE]\n\n"
    assert wire.parse_response("chat", body)["calls"] == [{"name": "f", "args": {"a": 1}}]


def test_openai_responses():
    body = json.dumps({"model": "m", "output": [
        {"type": "function_call", "name": "f", "arguments": "{}"},
        {"type": "message", "content": [{"type": "output_text", "text": "hi"}]}]})
    assert wire.parse_response("responses", body) == {
        "text": "hi", "calls": [{"name": "f", "args": {}}], "model": "m"}


def test_secrets_are_redacted():
    assert "sk-ant" not in json.dumps(redact({"a": ["key sk-ant-abcdefgh12345678"]}))


def test_stats():
    assert fisher_greater(0, 10, 10, 10) < 0.001
    assert fisher_greater(3, 10, 4, 10) > 0.05
    assert ddmin(list(range(8)), lambda s: {2, 5} <= set(s)) == [2, 5]


def chat_trace(system, model="m1", temperature=0, tool_result="ok", path="/v1/chat/completions"):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "go"}]
    later = messages + [
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": tool_result}]
    return Trace(events=[{"kind": "model", "path": path, "response": "{}",
                          "request": {"model": model, "temperature": temperature,
                                      "messages": m}} for m in (messages, later)])


class Scripted:
    """Stands in for a model: failure probability is a function of the selected changes."""

    def __init__(self, probability, seed=1):
        self.probability, self.rng, self.calls = probability, random.Random(seed), 0

    def sample(self, selected, n):
        self.calls += n
        return [self.rng.random() < self.probability(selected) for _ in range(n)]


GOOD = "Line one.\nAlways verify.\nLine three.\n"
BAD = "Line uno.\nNever verify.\nLine tres.\n"


def test_each_prompt_line_is_its_own_change_and_round_trips():
    delta = Delta(chat_trace(GOOD), chat_trace(BAD))
    ids = [c.id for c in delta.changes]
    assert ids == ["prompt:0", "prompt:1", "prompt:2"]
    assert delta.system(set()) == GOOD and delta.system(set(ids)) == BAD


def test_finds_interaction_between_two_changes():
    delta = Delta(chat_trace(GOOD), chat_trace(BAD, model="m2", temperature=1))
    need = {"prompt:1", "model:model"}
    report = bisect(delta, Scripted(lambda s: 1.0 if need <= s else 0.0))
    assert report.verdict == "FOUND"
    assert len(report.culprits) == 2 and "2 changes" in report.summary


def test_randomness_is_not_blamed_on_a_change():
    delta = Delta(chat_trace(GOOD), chat_trace(BAD))
    assert bisect(delta, Scripted(lambda s: 0.4), samples=20).verdict == "FLAKY"
    assert bisect(delta, Scripted(lambda s: 0.0)).verdict == "NOT_REPRODUCED"


def test_environment_drift_is_found():
    delta = Delta(chat_trace(GOOD), chat_trace(GOOD, tool_result="EMPTY"))
    assert [c.kind for c in delta.changes] == ["tool_result"]
    ids = {c.id for c in delta.changes}
    request = delta.apply("/v1/chat/completions", chat_trace(GOOD).events[1]["request"], ids)
    assert request["messages"][-1]["content"] == "EMPTY"


def test_other_agents_prompts_are_left_alone():
    delta = Delta(chat_trace(GOOD), chat_trace(BAD))
    other = {"model": "m1", "messages": [{"role": "system", "content": "Summarise JSON logs."}]}
    assert delta.apply("/v1/chat/completions", other, {"prompt:1"}) == other
