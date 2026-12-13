import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers import ROOT, fake_model, serve  # noqa: E402


@pytest.fixture
def upstream(monkeypatch, tmp_path):
    """Simulated model server, with the environment pointed at it."""
    server, url = serve(fake_model.Handler)
    monkeypatch.setenv("AGENT_BISECT_UPSTREAM_ANTHROPIC", url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setenv("DEMO_LEDGER", str(tmp_path / "ledger"))
    for var in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(var, raising=False)
    yield url
    server.shutdown()
    server.server_close()
