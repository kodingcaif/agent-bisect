"""Command line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import wire
from .bisect import bisect, first_divergence
from .changes import Delta
from .checks import Check, calls_and_text, signature
from .export import export_case
from .proxy import Proxy, Session
from .runners import RunRunner, StepRunner, TrialError, run_agent
from .trace import Trace, canonical


def _check_args(p):
    p.add_argument("--expect-tool", action="append", default=[], metavar="NAME")
    p.add_argument("--forbid-tool", action="append", default=[], metavar="NAME")
    p.add_argument("--expect-text", action="append", default=[], metavar="REGEX")
    p.add_argument("--forbid-text", action="append", default=[], metavar="REGEX")
    p.add_argument("--check", metavar="CMD", help="shell command; exit 0 means pass. "
                   "Gets $AGENT_BISECT_TRACE and $AGENT_BISECT_EXIT_CODE")


def _check_from(a) -> Check:
    return Check(expect_tools=a.expect_tool, forbid_tools=a.forbid_tool,
                 expect_text=a.expect_text, forbid_text=a.forbid_text, command=a.check)


def _describe(event: dict) -> str:
    if event["kind"] == "tool":
        flag = f" [{event.get('source')}{', error' if event['is_error'] else ''}]"
        return f"tool   {event['name']}({canonical(event['args'])[:80]}){flag}"
    if event["kind"] == "http":
        return f"http   {event['path']}"
    out = wire.parsed(event)
    what = ", ".join(c["name"] for c in out["calls"]) or repr(out["text"][:70])
    return f"model  {event['request'].get('model')} -> {what}"


def cmd_show(a):
    trace = Trace.load(a.trace)
    step = 0
    for ev in trace.events:
        step += ev["kind"] == "model"
        print(f"{step if ev['kind'] == 'model' else '':>3}  {_describe(ev)}")


def cmd_diff(a):
    good, bad = Trace.load(a.good), Trace.load(a.bad)
    delta = Delta(good, bad)
    print(f"{len(delta.changes)} captured change(s):")
    for c in delta.changes:
        print("  -", c)
    step = first_divergence(good, bad)
    print(f"Tool behaviour first diverges at model step {step}." if step
          else "No difference in tool calls at any shared step.")


def cmd_record(a):
    session = Session("record")
    code = run_agent(session, a.command, a.timeout)
    session.trace.meta = {"command": a.command, "exit_code": code}
    session.trace.save(a.output)
    print(f"[agent-bisect] recorded {len(session.trace.model_events)} model and "
          f"{len(session.trace.tool_events)} tool calls -> {a.output} (exit {code})",
          file=sys.stderr)
    for problem in session.problems:
        print(f"[agent-bisect] warning: {problem}", file=sys.stderr)
    if not session.trace.model_events:
        print("[agent-bisect] no model calls seen. Does your agent honour ANTHROPIC_BASE_URL / "
              "OPENAI_BASE_URL?", file=sys.stderr)
        return 2
    return code


def cmd_replay(a):
    source = Trace.load(a.trace)
    session = Session("replay", source=source, ignore=a.ignore, loose=a.loose)
    code = run_agent(session, a.command or source.meta.get("command"), a.timeout)
    left = session.unconsumed()
    for problem in session.problems:
        print(f"[agent-bisect] {problem}", file=sys.stderr)
    faithful = not session.problems and not left
    print(f"[agent-bisect] replay {'matched' if faithful else 'DIVERGED'}: exit {code}, "
          f"{left} recorded model call(s) unused, no live calls", file=sys.stderr)
    return code if faithful else 3


def cmd_fork(a):
    source = Trace.load(a.trace)
    if not 1 <= a.at <= len(source.model_events):
        raise TrialError(f"--at must be between 1 and {len(source.model_events)}")
    system = Path(a.system_file).read_text(encoding="utf-8") if a.system_file else None
    toolset = json.loads(Path(a.tools_file).read_text(encoding="utf-8")) if a.tools_file else None

    def rewrite(path, req):
        api, req = wire.api_of(path), dict(req)
        if a.model:
            req["model"] = a.model
        if system is not None:
            if "messages" in req:
                req["messages"] = list(req["messages"])
            wire.set_system(api, req, system)
        if toolset is not None:
            req["tools"] = toolset
        if a.temperature is not None:
            req["temperature"] = a.temperature
        return req

    session = Session("fork", source=source, rewrite=rewrite, fork_at=a.at,
                      tool_policy=a.tools, ignore=a.ignore)
    code = run_agent(session, a.command or source.meta.get("command"), a.timeout)
    session.trace.meta = {"command": a.command or source.meta.get("command"), "exit_code": code,
                          "forked_from": a.trace, "at_step": a.at}
    session.trace.save(a.output)
    old, new = source.model_events, session.trace.model_events
    print(f"\nFork at model step {a.at} -> {a.output} (exit {code})")
    for i in range(a.at - 1, max(len(old), len(new))):
        before = _describe(old[i]) if i < len(old) else "-"
        after = _describe(new[i]) if i < len(new) else "-"
        same = i < len(old) and i < len(new) and \
            signature(wire.parsed(old[i])["calls"], True) == \
            signature(wire.parsed(new[i])["calls"], True)
        print(f" step {i + 1} {'same' if same else 'DIFF'}\n   was {before}\n   now {after}")
    for problem in session.problems:
        print(f"[agent-bisect] {problem}", file=sys.stderr)
    return 0


def cmd_bisect(a):
    good, bad = Trace.load(a.good), Trace.load(a.bad)
    delta = Delta(good, bad)
    check = _check_from(a)
    command = a.command
    if a.samples < 4:
        raise TrialError("--samples below 4 cannot reach significance")
    if command:
        if check.is_empty():
            check.same_calls_as = signature(calls_and_text(good)[0], a.match_args)
            check.match_args = a.match_args
            print("No check given: a trial fails if its tool calls differ from the good run.",
                  file=sys.stderr)
        runner = RunRunner(delta, good, bad, command, check, a.timeout, a.tools)
    else:
        step = a.step or first_divergence(good, bad, a.match_args)
        if not step:
            if check.is_empty():
                raise TrialError("the runs request the same tools at every step; "
                                 "give a check and --step, or an agent command after --")
            step = len(good.model_events)
        if not 1 <= step <= len(good.model_events):
            raise TrialError(f"--step must be between 1 and {len(good.model_events)}")
        if check.is_empty():
            expected = wire.parsed(good.model_events[step - 1])["calls"]
            check.same_calls_as = signature(expected, a.match_args)
            check.match_args = a.match_args
        print(f"Resampling model step {step} (no tools are executed).", file=sys.stderr)
        runner = StepRunner(delta, good, step, check, a.workers)
    report = bisect(delta, runner, a.samples, a.alpha,
                    log=lambda s: print("  " + s, file=sys.stderr))
    print(report.render())
    if a.json:
        Path(a.json).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return 0 if report.verdict == "FOUND" else 1


def cmd_export(a):
    source = Trace.load(a.trace)
    check = _check_from(a)
    if check.is_empty():
        raise TrialError("say what correct behaviour is, e.g. --expect-tool or --forbid-tool")
    if not a.command and not 1 <= a.step <= len(source.model_events):
        raise TrialError(f"--step must be between 1 and {len(source.model_events)}")
    folder = export_case(a.out, a.name, source, check, a.step, a.command, a.samples,
                         a.min_pass, a.system_file, a.model)
    print(f"Wrote {folder}/\nRun it with: pytest {folder}")
    print("Review case.json before committing: it contains recorded request and tool data.")


def cmd_serve(a):
    session = Session("record")
    with Proxy(session, a.port) as proxy:
        print(f"Recording on {proxy.url}\n  export ANTHROPIC_BASE_URL={proxy.url}\n"
              f"  export OPENAI_BASE_URL={proxy.url}/v1\n  export AGENT_BISECT_URL={proxy.url}\n"
              "Ctrl-C to stop and save.", file=sys.stderr)
        import threading
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
    session.trace.save(a.output)
    print(f"saved {a.output}", file=sys.stderr)


def cmd_mcp(a):
    from .mcp import serve
    return serve(a.command)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agent-bisect", description="git bisect for AI agent failures",
                                epilog="Put the agent command last, after --")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_)
        s.set_defaults(fn=fn)
        return s

    s = add("record", cmd_record, "run an agent and record it")
    s.add_argument("-o", "--output", required=True)
    s = add("serve", cmd_serve, "standalone recording proxy")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--port", type=int, default=8787)
    s = add("show", cmd_show, "print a trace")
    s.add_argument("trace")
    s = add("diff", cmd_diff, "list what changed between two runs")
    s.add_argument("good"); s.add_argument("bad")
    s = add("replay", cmd_replay, "re-run offline from a recording")
    s.add_argument("trace")
    s.add_argument("--loose", action="store_true", help="answer changed requests in order")
    s = add("fork", cmd_fork, "replay up to a step, then change something")
    s.add_argument("trace")
    s.add_argument("--at", type=int, required=True, help="model step, from 1")
    s.add_argument("-o", "--output", default="fork.trace")
    s.add_argument("--model"); s.add_argument("--system-file"); s.add_argument("--tools-file")
    s.add_argument("--temperature", type=float)
    s.add_argument("--tools", choices=["block", "stub", "live"], default="block",
                   help="what to do with a tool call that was never recorded")
    s = add("bisect", cmd_bisect, "find the change that broke it")
    s.add_argument("good"); s.add_argument("bad")
    s.add_argument("--samples", type=int, default=10)
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--step", type=int, help="model step to resample (default: first divergence)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--match-args", action="store_true", help="compare tool arguments too")
    s.add_argument("--tools", choices=["block", "stub", "live"], default="block")
    s.add_argument("--json", help="also write the report as JSON")
    _check_args(s)
    s = add("export", cmd_export, "write a pytest regression test")
    s.add_argument("trace")
    s.add_argument("--name", required=True)
    s.add_argument("--out", default="tests/agent_regressions")
    s.add_argument("--step", type=int, default=1)
    s.add_argument("--samples", type=int, default=5)
    s.add_argument("--min-pass", type=float, default=0.8)
    s.add_argument("--system-file", help="test the prompt in this file, not the recorded one")
    s.add_argument("--model")
    _check_args(s)
    add("mcp", cmd_mcp, "wrap a stdio MCP server")
    for name in ("replay", "fork"):
        sub.choices[name].add_argument("--ignore", action="append", default=[], metavar="REGEX",
                                       help="ignore matching text when comparing requests")
    for name in ("record", "replay", "fork", "bisect"):
        sub.choices[name].add_argument("--timeout", type=float, default=300)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = []
    if "--" in argv:
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1:]
    args = build_parser().parse_args(argv)
    args.command = command
    if args.cmd in ("record", "mcp") and not command:
        print("agent-bisect: give the command after --", file=sys.stderr)
        return 2
    try:
        return args.fn(args) or 0
    except (TrialError, ValueError, OSError) as exc:
        print(f"agent-bisect: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
