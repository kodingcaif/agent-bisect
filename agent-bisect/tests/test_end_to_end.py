import json
import os
import subprocess
import sys
import textwrap

import pytest

from agent_bisect.cli import main
from agent_bisect.proxy import Proxy, Session
from agent_bisect.trace import Trace
from helpers import DEMO, ROOT


def agent(version):
    return ["--", sys.executable, str(DEMO / "agent.py"), version]


def record(tmp_path, version, wants_lookup):
    path = str(tmp_path / f"{version}.trace")
    for _ in range(8):
        assert main(["record", "-o", path, *agent(version)]) == 0
        names = [e["name"] for e in Trace.load(path).tool_events]
        if ("lookup_order" in names) == wants_lookup:
            return path
    pytest.fail("could not record the typical behaviour")


def ledger(tmp_path):
    return (tmp_path / "ledger").read_text().splitlines()


def test_replay_has_no_side_effects_and_no_network(upstream, tmp_path, monkeypatch):
    path = record(tmp_path, "bad", False)
    before = ledger(tmp_path)
    monkeypatch.setenv("AGENT_BISECT_UPSTREAM_ANTHROPIC", "http://127.0.0.1:1")
    assert main(["replay", path, *agent("bad")]) == 0
    assert ledger(tmp_path) == before


def test_replay_reports_divergence(upstream, tmp_path):
    path = record(tmp_path, "good", True)
    assert main(["replay", path, *agent("bad")]) == 3


def test_fork_blocks_unrecorded_side_effects(upstream, tmp_path):
    path = record(tmp_path, "good", True)
    trace = Trace.load(path)
    trace.events = [e for e in trace.events if e.get("name") != "issue_refund"]
    trace.save(path)
    before = ledger(tmp_path)
    out = str(tmp_path / "fork.trace")
    main(["fork", path, "--at", "2", "--temperature", "0.5", "-o", out, *agent("good")])
    assert ledger(tmp_path) == before
    assert any(e.get("source") == "blocked" for e in Trace.load(out).tool_events)


def test_bisect_full_agent_runs(upstream, tmp_path):
    good, bad = record(tmp_path, "good", True), record(tmp_path, "bad", False)
    before = ledger(tmp_path)
    report = str(tmp_path / "report.json")
    # The agent command stays on the good code; the proxy applies each candidate.
    code = main(["bisect", good, bad, "--expect-tool", "lookup_order", "--json", report,
                 "--samples", "8", *agent("good")])
    data = json.loads(open(report).read())
    assert code == 0, data
    assert len(data["culprits"]) == 1 and "look up" in data["culprits"][0]
    assert ledger(tmp_path) == before


def test_export_run_case(upstream, tmp_path):
    good = record(tmp_path, "good", True)
    out = tmp_path / "reg"
    assert main(["export", good, "--name", "refund", "--expect-tool", "lookup_order",
                 "--out", str(out), *agent("good")]) == 0
    before = ledger(tmp_path)
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          str(out)], capture_output=True, text=True,
                         env=dict(os.environ, AGENT_BISECT_REQUIRE_LIVE="1"))
    assert run.returncode == 0, run.stdout + run.stderr
    assert ledger(tmp_path) == before


def test_mcp_wrapper_replays_without_calling_the_server(tmp_path, monkeypatch):
    marker = tmp_path / "executed"
    server = tmp_path / "server.py"
    server.write_text(textwrap.dedent(f"""
        import json, sys
        for line in sys.stdin:
            msg = json.loads(line)
            if msg.get("method") == "tools/call":
                open({str(marker)!r}, "a").write("x")
                print(json.dumps({{"jsonrpc": "2.0", "id": msg["id"], "result":
                      {{"content": [{{"type": "text", "text": "sent"}}]}}}}), flush=True)
    """))
    call = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "send_email", "arguments": {"to": "a"}}}) + "\n"
    monkeypatch.setenv("PYTHONPATH", str(ROOT))

    def run(session):
        with Proxy(session) as proxy:
            proc = subprocess.Popen(
                [sys.executable, "-m", "agent_bisect", "mcp", "--", sys.executable, str(server)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=proxy.env())
            proc.stdin.write(call)
            proc.stdin.flush()
            reply = json.loads(proc.stdout.readline())
            proc.stdin.close()
            proc.wait(timeout=10)
        return reply

    recording = Session("record")
    first = run(recording)
    assert marker.read_text() == "x"
    second = run(Session("replay", source=recording.trace))
    assert second["result"] == first["result"] and marker.read_text() == "x"
