"""Starts the real app (with its MCP servers, without the scheduler) and checks the tools.
Needs Node for the filesystem server, so it is not part of run.py:  venv/bin/python tests/startup.py"""
import common  # noqa: F401
from fastapi.testclient import TestClient

import main
from scheduler import runner

runner.scheduler.start = lambda *args, **kwargs: None
runner.scheduler.shutdown = lambda *args, **kwargs: None
with TestClient(main.app) as client:
    assert client.get("/health").json() == {"status": "ok"}
    chat = main.app.state.graph.nodes["tools"].bound.tools_by_name
    scheduled = runner._graph.nodes["tools"].bound.tools_by_name
    assert "delegate" in chat and "schedule_task" in chat
    assert "delegate" in scheduled and "schedule_task" not in scheduled
    print("startup ok:", ", ".join(sorted(chat)))
