"""Official SDKs, streaming and not, record then replay offline."""
import json
import subprocess
import sys
import textwrap
from http.server import BaseHTTPRequestHandler

import pytest

from agent_bisect import wire
from agent_bisect.cli import main
from agent_bisect.trace import Trace
from helpers import serve

pytest.importorskip("anthropic")
pytest.importorskip("openai")

USAGE = {"input_tokens": 1, "output_tokens": 1}


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        anthropic = "messages" in self.path and "chat" not in self.path
        if req.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            if anthropic:
                msg = {"id": "m1", "type": "message", "role": "assistant", "model": "x",
                       "content": [], "stop_reason": None, "stop_sequence": None, "usage": USAGE}
                events = [
                    {"type": "message_start", "message": msg},
                    {"type": "content_block_start", "index": 0,
                     "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "hello"}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                     "usage": {"output_tokens": 1}},
                    {"type": "message_stop"}]
                for e in events:
                    self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
                    self.wfile.flush()
            else:
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "x",
                         "choices": [{"index": 0, "delta": {"content": "hello"},
                                      "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
            return
        if anthropic:
            body = {"id": "m", "type": "message", "role": "assistant", "model": "x",
                    "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn",
                    "usage": USAGE}
        else:
            body = {"id": "c", "object": "chat.completion", "created": 1, "model": "x",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "hello"}}]}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


AGENT = textwrap.dedent('''
    import asyncio, anthropic, openai
    from agent_bisect import tool

    @tool
    async def clock() -> str:
        return "noon"

    m = [{"role": "user", "content": "hi"}]
    a = anthropic.Anthropic()
    assert a.messages.create(model="x", max_tokens=5, messages=m).content[0].text == "hello"
    with a.messages.stream(model="x", max_tokens=5, messages=m) as s:
        assert "".join(s.text_stream) == "hello"
    o = openai.OpenAI()
    assert o.chat.completions.create(model="x", messages=m).choices[0].message.content == "hello"
    parts = o.chat.completions.create(model="x", messages=m, stream=True)
    assert "".join(c.choices[0].delta.content or "" for c in parts) == "hello"
    assert asyncio.run(clock()) == "noon"
''')


def test_official_sdks_record_and_replay(tmp_path, monkeypatch):
    server, url = serve(Upstream)
    for name in ("ANTHROPIC", "OPENAI"):
        monkeypatch.setenv(f"AGENT_BISECT_UPSTREAM_{name}", url)
        monkeypatch.setenv(f"{name}_API_KEY", "test")
    script = tmp_path / "agent.py"
    script.write_text(AGENT)
    path = str(tmp_path / "t.trace")
    try:
        assert main(["record", "-o", path, "--", sys.executable, str(script)]) == 0
    finally:
        server.shutdown()
        server.server_close()
    trace = Trace.load(path)
    assert [wire.parsed(e)["text"] for e in trace.model_events] == ["hello"] * 4
    assert [e["name"] for e in trace.tool_events] == ["clock"]
    assert main(["replay", path, "--", sys.executable, str(script)]) == 0  # upstream is gone
