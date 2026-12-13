"""Stdio MCP wrapper: `agent-bisect mcp -- <server command>`.

Sits between an MCP client and server so tools/call is recorded and replayed.
Everything else (initialize, tools/list, ...) passes straight through.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

from . import tools


def serve(command: list[str], stdin=None, stdout=None) -> int:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    server = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              encoding="utf-8")
    pending: dict = {}
    lock = threading.Lock()

    def emit(line: str):
        with lock:
            stdout.write(line if line.endswith("\n") else line + "\n")
            stdout.flush()

    def reply(msg_id, result):
        emit(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}))

    def from_server():
        for line in server.stdout:
            try:
                msg = json.loads(line)
                if "method" not in msg and msg.get("id") in pending:
                    ticket = pending.pop(msg["id"])
                    error = "error" in msg
                    value = msg.get("error") if error else msg.get("result")
                    tools.end(ticket, value, error or bool((value or {}).get("isError")))
            except (ValueError, AttributeError, OSError):
                pass
            emit(line)

    reader = threading.Thread(target=from_server, daemon=True)
    reader.start()
    for line in stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            msg = None
        if isinstance(msg, dict) and msg.get("method") == "tools/call" \
                and os.environ.get("AGENT_BISECT_URL"):
            params = msg.get("params", {})
            try:
                decision = tools.begin(params.get("name"), params.get("arguments") or {})
            except OSError as exc:  # fail closed: never run a tool we cannot account for
                decision = {"action": "block", "reason": f"agent-bisect unreachable: {exc}"}
            if decision["action"] == "return":
                reply(msg["id"], decision["result"])
                continue
            if decision["action"] == "block":
                reply(msg["id"], {"isError": True, "content": [
                    {"type": "text", "text": decision["reason"]}]})
                continue
            pending[msg["id"]] = decision["ticket"]
        server.stdin.write(line)
        server.stdin.flush()
    server.stdin.close()
    code = server.wait()
    reader.join(timeout=5)
    return code
