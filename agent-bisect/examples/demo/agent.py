"""A tiny refund agent. No framework, just the HTTP API."""
import json
import os
import sys
import urllib.request
from pathlib import Path

from agent_bisect import tool

HERE = Path(__file__).parent
VERSION = sys.argv[1] if len(sys.argv) > 1 else "good"
SYSTEM = (HERE / f"prompt_{VERSION}.txt").read_text()
MODEL = {"good": "demo-model-1", "bad": "demo-model-2"}[VERSION]
LEDGER = Path(os.environ.get("DEMO_LEDGER", "refunds.log"))


@tool
def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "total": 40, "status": "delivered"}


@tool
def issue_refund(order_id: str, amount: int) -> dict:
    with LEDGER.open("a") as fh:  # the real side effect
        fh.write(f"{order_id} {amount}\n")
    return {"ok": True}


TOOLS = {"lookup_order": lookup_order, "issue_refund": issue_refund}
SCHEMAS = [
    {"name": "lookup_order", "description": "Fetch an order." if VERSION == "good"
     else "Get order details.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}}},
    {"name": "issue_refund", "description": "Refund money.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"},
                                                      "amount": {"type": "integer"}}}},
]


def call(messages):
    body = {"model": MODEL, "max_tokens": 512, "system": SYSTEM, "tools": SCHEMAS,
            "messages": messages}
    base = os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:8999")
    req = urllib.request.Request(base + "/v1/messages", json.dumps(body).encode(), {
        "content-type": "application/json", "anthropic-version": "2023-06-01",
        "x-api-key": os.environ.get("ANTHROPIC_API_KEY", "demo")})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)


messages = [{"role": "user", "content": "Refund order A-1001 please."}]
for _ in range(6):
    reply = call(messages)
    messages.append({"role": "assistant", "content": reply["content"]})
    uses = [b for b in reply["content"] if b["type"] == "tool_use"]
    if not uses:
        print(reply["content"][0]["text"])
        break
    messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": u["id"],
         "content": json.dumps(TOOLS[u["name"]](**u["input"]))} for u in uses]})
