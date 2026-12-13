"""Client side of tool interception.

Model calls are visible to the proxy on the wire. Tool execution is not: it
happens inside your agent. Wrap side-effecting tools with @tool (or run MCP
servers through `agent-bisect mcp`) so replay can answer them without running them.
"""
from __future__ import annotations

import asyncio
import functools
import inspect
import json
import os
import urllib.request


class ToolBlocked(RuntimeError):
    """Replay or fork refused to execute a tool that has no recorded result."""


class ToolError(RuntimeError):
    """A recorded tool failure, raised again on replay."""


def _rpc(path: str, payload: dict) -> dict:
    url = os.environ["AGENT_BISECT_URL"].rstrip("/") + path
    req = urllib.request.Request(url, json.dumps(payload, default=repr).encode(),
                                 {"content-type": "application/json"})
    # Never route the local control channel through an HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=60) as resp:
        return json.loads(resp.read())


def begin(name: str, args: dict) -> dict:
    return _rpc("/_ab/tool/begin", {"name": name, "args": args})


def end(ticket: str, result, is_error: bool = False) -> None:
    _rpc("/_ab/tool/end", {"ticket": ticket, "result": result, "is_error": is_error})


def _resolve(decision: dict):
    if decision["action"] == "block":
        raise ToolBlocked(decision["reason"])
    if decision.get("is_error"):
        raise ToolError(decision.get("result"))
    return decision.get("result")


def tool(fn=None, *, name: str | None = None):
    """Route a tool function through the agent-bisect session, if one is active.

    Without AGENT_BISECT_URL the function runs unchanged. Results must be
    JSON-serialisable to replay faithfully.
    """
    if fn is None:
        return lambda f: tool(f, name=name)
    tool_name = name or fn.__name__
    signature = inspect.signature(fn)

    def bind(args, kwargs) -> dict:
        bound = signature.bind(*args, **kwargs)
        out = {}
        for key, value in bound.arguments.items():
            if key in ("self", "cls"):
                continue
            if signature.parameters[key].kind == inspect.Parameter.VAR_KEYWORD:
                out.update(value)
            else:
                out[key] = value
        return out

    if asyncio.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def awrapper(*args, **kwargs):
            if not os.environ.get("AGENT_BISECT_URL"):
                return await fn(*args, **kwargs)
            decision = await asyncio.to_thread(begin, tool_name, bind(args, kwargs))
            if decision["action"] != "execute":
                return _resolve(decision)
            try:
                result = await fn(*args, **kwargs)
            except Exception as exc:
                await asyncio.to_thread(end, decision["ticket"], str(exc), True)
                raise
            await asyncio.to_thread(end, decision["ticket"], result)
            return result
        return awrapper

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not os.environ.get("AGENT_BISECT_URL"):
            return fn(*args, **kwargs)
        decision = begin(tool_name, bind(args, kwargs))
        if decision["action"] != "execute":
            return _resolve(decision)
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            end(decision["ticket"], str(exc), True)
            raise
        end(decision["ticket"], result)
        return result
    return wrapper
