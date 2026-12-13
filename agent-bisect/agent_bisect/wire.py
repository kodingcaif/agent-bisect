"""Everything provider-specific: Anthropic Messages, OpenAI Chat and Responses.

Responses (streamed or not) are normalised to {"text", "calls", "model"}.
"""
from __future__ import annotations

import copy
import json

from .trace import canonical

PARAM_KEYS = ("temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens",
              "max_output_tokens", "tool_choice", "thinking", "reasoning",
              "reasoning_effort", "output_config", "response_format", "stop_sequences")


def api_of(path: str) -> str | None:
    path = path.split("?")[0].rstrip("/")
    if path.endswith("/v1/messages"):
        return "anthropic"
    if path.endswith("/chat/completions"):
        return "chat"
    if path.endswith("/responses"):
        return "responses"
    return None


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    return canonical(content)


def _json_or_raw(text):
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text or "{}")
    except ValueError:
        return {"_raw": text}


# ---------------------------------------------------------------- requests

def system_of(api: str, req: dict) -> str:
    if api == "anthropic":
        return _text_of(req.get("system"))
    if api == "responses":
        return req.get("instructions") or ""
    return "\n".join(_text_of(m.get("content")) for m in req.get("messages", [])
                     if m.get("role") in ("system", "developer"))


def set_system(api: str, req: dict, text: str) -> None:
    if api == "anthropic":
        req["system"] = text
    elif api == "responses":
        req["instructions"] = text
    else:
        messages = req.get("messages", [])
        role = next((m["role"] for m in messages
                     if m.get("role") in ("system", "developer")), "system")
        rest = [m for m in messages if m.get("role") not in ("system", "developer")]
        req["messages"] = ([{"role": role, "content": text}] if text else []) + rest


def tool_name(definition: dict) -> str:
    return (definition.get("function") or {}).get("name") or definition.get("name") \
        or definition.get("type", "?")


def tools_of(req: dict) -> dict[str, dict]:
    return {tool_name(t): t for t in req.get("tools") or []}


def params_of(req: dict) -> dict:
    return {k: req[k] for k in PARAM_KEYS if k in req}


def _items(api: str, req: dict) -> list:
    items = req.get("input") if api == "responses" else req.get("messages")
    if isinstance(items, str):
        return [{"role": "user", "content": items}]
    return items or []


def first_user_text(api: str, req: dict) -> str:
    for item in _items(api, req):
        if item.get("role") == "user":
            return _text_of(item.get("content"))
    return ""


def set_first_user_text(api: str, req: dict, text: str) -> None:
    if api == "responses" and isinstance(req.get("input"), str):
        req["input"] = text
        return
    for item in _items(api, req):
        if item.get("role") == "user":
            content = item.get("content")
            if isinstance(content, list):
                others = [b for b in content if b.get("type") not in ("text", "input_text")]
                kind = "input_text" if api == "responses" else "text"
                item["content"] = [{"type": kind, "text": text}] + others
            else:
                item["content"] = text
            return


def _call_slots(api: str, req: dict):
    """Yield (id, name, args) for every tool call in the request history."""
    for item in _items(api, req):
        if api == "responses":
            if item.get("type") == "function_call":
                yield item.get("call_id"), item.get("name"), _json_or_raw(item.get("arguments"))
        elif api == "chat":
            for call in item.get("tool_calls") or []:
                fn = call.get("function", {})
                yield call.get("id"), fn.get("name"), _json_or_raw(fn.get("arguments"))
        elif isinstance(item.get("content"), list):
            for block in item["content"]:
                if block.get("type") == "tool_use":
                    yield block.get("id"), block.get("name"), block.get("input")


def _result_slots(api: str, req: dict):
    """Yield (call_id, container, field) for every tool result in the history."""
    for item in _items(api, req):
        if api == "responses":
            if item.get("type") == "function_call_output":
                yield item.get("call_id"), item, "output"
        elif api == "chat":
            if item.get("role") == "tool":
                yield item.get("tool_call_id"), item, "content"
        elif isinstance(item.get("content"), list):
            for block in item["content"]:
                if block.get("type") == "tool_result":
                    yield block.get("tool_use_id"), block, "content"


def call_key(name: str, args) -> str:
    return f"{name}({canonical(args)})"


def tool_results(api: str, req: dict) -> dict[str, object]:
    calls = {i: call_key(n, a) for i, n, a in _call_slots(api, req)}
    return {calls[i]: box.get(field) for i, box, field in _result_slots(api, req) if i in calls}


def set_tool_results(api: str, req: dict, replacements: dict[str, object]) -> None:
    calls = {i: call_key(n, a) for i, n, a in _call_slots(api, req)}
    for call_id, box, field in _result_slots(api, req):
        key = calls.get(call_id)
        if key in replacements:
            box[field] = copy.deepcopy(replacements[key])


# ---------------------------------------------------------------- responses

def _sse_events(body: str):
    for line in body.splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            if data and data != "[DONE]":
                try:
                    yield json.loads(data)
                except ValueError:
                    continue


def parse_response(api: str, body: str, content_type: str = "") -> dict:
    streamed = "text/event-stream" in content_type or body.lstrip().startswith(("event:", "data:"))
    if streamed:
        return _parse_stream(api, body)
    try:
        data = json.loads(body)
    except ValueError:
        return {"text": "", "calls": [], "model": None}
    text, calls = [], []
    if api == "anthropic":
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append({"name": block["name"], "args": block.get("input")})
    elif api == "chat":
        message = ((data.get("choices") or [{}])[0]).get("message") or {}
        text.append(message.get("content") or "")
        for call in message.get("tool_calls") or []:
            fn = call.get("function", {})
            calls.append({"name": fn.get("name"), "args": _json_or_raw(fn.get("arguments"))})
    else:
        for item in data.get("output") or []:
            if item.get("type") == "function_call":
                calls.append({"name": item.get("name"), "args": _json_or_raw(item.get("arguments"))})
            elif item.get("type") == "message":
                text.extend(c.get("text", "") for c in item.get("content") or [])
    return {"text": "".join(text), "calls": calls, "model": data.get("model")}


def _parse_stream(api: str, body: str) -> dict:
    text, calls, model = [], {}, None
    for ev in _sse_events(body):
        if api == "anthropic":
            kind = ev.get("type")
            if kind == "message_start":
                model = ev.get("message", {}).get("model")
            elif kind == "content_block_start" and ev["content_block"].get("type") == "tool_use":
                calls[ev["index"]] = {"name": ev["content_block"]["name"], "args": ""}
            elif kind == "content_block_delta":
                delta = ev.get("delta", {})
                if delta.get("type") == "text_delta":
                    text.append(delta.get("text", ""))
                elif delta.get("type") == "input_json_delta" and ev["index"] in calls:
                    calls[ev["index"]]["args"] += delta.get("partial_json", "")
        elif api == "chat":
            model = ev.get("model") or model
            for choice in ev.get("choices") or []:
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                text.append(delta.get("content") or "")
                for part in delta.get("tool_calls") or []:
                    slot = calls.setdefault(part.get("index", 0), {"name": "", "args": ""})
                    fn = part.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
        elif ev.get("type") == "response.completed":
            return parse_response(api, json.dumps(ev.get("response", {})))
    ordered = [calls[k] for k in sorted(calls)]
    for call in ordered:
        call["args"] = _json_or_raw(call["args"])
    return {"text": "".join(text), "calls": ordered, "model": model}


def parsed(event: dict) -> dict:
    """Normalised response of a recorded model event."""
    api = api_of(event["path"])
    return parse_response(api, event["response"], event.get("content_type", ""))
