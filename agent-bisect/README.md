# agent-bisect

`git bisect` for AI agent failures. An agent passed last week and fails today: was it the
prompt, the model, a tool schema, the data, or luck?

No runtime dependencies. Python 3.10+.

## Try it (no API key)

```bash
pip install -e .
./examples/demo/run_demo.sh
```

The demo uses a **simulated** model with scripted behaviour. It shows the tool working, not
anything about real models.

## Use it on your agent

**1. Mark tools that have side effects.** Without this, replay cannot stop them running.

```python
from agent_bisect import tool

@tool
def issue_refund(order_id: str, amount: int) -> dict: ...
```

For MCP servers, change the server command to `agent-bisect mcp -- <original command>` and make
sure your MCP client passes `AGENT_BISECT_URL` through to it.

**2. Record.** Your agent must honour `ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL` (the official
SDKs do).

```bash
agent-bisect record -o good.trace -- python my_agent.py   # on the version that works
agent-bisect record -o bad.trace  -- python my_agent.py   # on the version that fails
agent-bisect diff good.trace bad.trace
```

**3. Bisect.**

```bash
# Cheap: resample only the step where behaviour diverged. No agent code, no tools run.
agent-bisect bisect good.trace bad.trace

# Faithful: run the whole agent for every trial, with your own definition of "pass".
agent-bisect bisect good.trace bad.trace --expect-tool lookup_order -- python my_agent.py
```

**4. Replay, fork, export.**

```bash
agent-bisect replay bad.trace                       # offline, recorded answers only
agent-bisect fork bad.trace --at 3 --system-file prompt.txt
agent-bisect export good.trace --name "look up first" --expect-tool lookup_order \
    --system-file prompts/support.txt
pytest tests/agent_regressions
```

Checks: `--expect-tool`, `--forbid-tool`, `--expect-text`, `--forbid-text`, and
`--check "cmd"` (exit 0 = pass; reads `$AGENT_BISECT_TRACE`). With none, "pass" means
"asks for the same tools as the good run".

## How bisect decides

1. Splits the good-to-bad difference into single changes: model, each prompt line, each tool
   schema, each request parameter, the user input, each drifted tool result.
2. Samples the good and bad configurations. If a Fisher exact test cannot separate them, it
   says `FLAKY` or `NOT_REPRODUCED` and blames nothing.
3. Delta-debugs to a minimal set of changes, so two changes that only fail together are found.
4. Re-tests that set on fresh samples, both added to good and removed from bad.

| Verdict | Meaning | Exit |
|---|---|---|
| `FOUND` | These changes reproduce the failure | 0 |
| `FLAKY` | Failures happen at indistinguishable rates: randomness | 1 |
| `NOT_REPRODUCED` | Cause is outside what was captured, or very rare | 1 |
| `INCONCLUSIVE` | Too few samples to tell | 1 |

Cost: roughly `samples x (configurations tried + 6)` trials. In run mode each trial is several
model calls. The demo's 4 changes at `--samples 10` took 110 calls.

## Exported tests

- **Step case** (default): sends the recorded request live, several times. `--system-file` and
  `--model` make it test what is in your repo now; tool schemas stay as recorded. The prompt
  path is relative to where pytest runs.
- **Run case** (add `-- <command>`): runs your current agent, with tools answered from the
  recording.

Both need API access in CI. Without it they **skip**; set `AGENT_BISECT_REQUIRE_LIVE=1` to
fail instead.

```yaml
- run: pip install -e . pytest && pytest tests/agent_regressions
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
    AGENT_BISECT_REQUIRE_LIVE: "1"
```

## Limits

- **Only wrapped tools are safe.** An unwrapped tool runs for real during replay, fork and
  bisect. So do side effects outside tools (database writes in agent code, for example).
- Supports Anthropic Messages, OpenAI Chat Completions and Responses over HTTP. Not Bedrock,
  Vertex, WebSockets, or server-side conversation state (`previous_response_id`).
- Provider-hosted tools (web search, code execution) run at the provider on every live call.
- Replay needs identical requests. Use `--ignore REGEX` for timestamps and random ids.
- Bisect assumes one main system prompt. Sub-agents with different prompts are left unchanged.
- A provider silently updating a model behind the same name cannot be bisected.
- A tool call with arguments never recorded is blocked, which can fail a trial by itself.
  The report says how often this happened.
- Testing many candidates raises the chance of a fluke. The confirm step reduces it, not to zero.
- Traces hold full prompts and tool data. Common key formats are redacted; personal data is not.

## Related work

Record/replay/fork tools for agents already exist, for example
[retrial](https://pypi.org/project/retrial/) (which bisects over *steps*) and
[redbg](https://pypi.org/project/redbg/). agent-bisect's focus is bisecting over *what changed*
between two runs, with repeated sampling.
