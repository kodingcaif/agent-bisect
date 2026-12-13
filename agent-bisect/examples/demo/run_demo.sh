#!/usr/bin/env bash
# Full record -> diff -> bisect -> replay -> export loop against the simulated model.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="$(mktemp -d)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export AGENT_BISECT_UPSTREAM_ANTHROPIC=http://127.0.0.1:8999
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export ANTHROPIC_API_KEY=demo
export DEMO_LEDGER="$WORK/refunds.log"
ab() { python3 -m agent_bisect "$@"; }

python3 "$HERE/fake_model.py" 8999 & SERVER=$!
trap 'kill $SERVER' EXIT
sleep 0.5
cd "$WORK"

echo "== 1. record a good and a bad run"
# The simulated model is random, so re-record until each run shows its typical behaviour.
for _ in 1 2 3 4 5; do ab record -o good.trace -- python3 "$HERE/agent.py" good
  ab show good.trace | grep -q "tool   lookup_order" && break; done
for _ in 1 2 3 4 5; do ab record -o bad.trace -- python3 "$HERE/agent.py" bad
  ab show bad.trace | grep -q "tool   lookup_order" || break; done
ab show bad.trace

echo "== 2. what changed?"
ab diff good.trace bad.trace

echo "== 3. which change broke it?"
ab bisect good.trace bad.trace --samples 10 2>/dev/null

echo "== 4. replay the bad run: the refund must NOT be issued again"
before=$(wc -l < "$DEMO_LEDGER")
ab replay bad.trace -- python3 "$HERE/agent.py" bad
echo "ledger lines before=$before after=$(wc -l < "$DEMO_LEDGER")"

echo "== 5. export a regression test and run it"
ab export good.trace --name "look up before refund" --expect-tool lookup_order \
  --system-file "$HERE/prompt_good.txt" --out "$WORK/regressions"
python3 -m pytest -q -p no:cacheprovider "$WORK/regressions"
echo "Artifacts are in $WORK"
