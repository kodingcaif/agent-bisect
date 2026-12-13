"""A SIMULATED Anthropic-style model, so the demo runs offline with no API key.

It is not a language model. Behaviour is scripted:
  * if the system prompt says to look up the order first, it does (98% of the time);
  * otherwise it jumps straight to issuing the refund (with a 5% chance of looking anyway).
The model name, tone lines and tool wording have no effect, so bisect has
decoys it must rule out.
"""
import json
import random
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        done = [b["name"] for m in req["messages"] if isinstance(m["content"], list)
                for b in m["content"] if b.get("type") == "tool_use"]
        careful = "look up the order" in str(req.get("system", "")).lower()
        look_first = random.random() < (0.98 if careful else 0.05)
        if not done and look_first:
            block = ("lookup_order", {"order_id": "A-1001"})
        elif "issue_refund" not in done:
            block = ("issue_refund", {"order_id": "A-1001", "amount": 40})
        else:
            block = None
        content = ([{"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:12],
                     "name": block[0], "input": block[1]}] if block else
                   [{"type": "text", "text": "Your refund is done."}])
        body = json.dumps({"id": "msg_" + uuid.uuid4().hex[:12], "type": "message",
                           "role": "assistant", "model": req["model"], "content": content,
                           "stop_reason": "tool_use" if block else "end_turn",
                           "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8999
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
