"""Retrying a model and falling back to the next one."""
import asyncio
import os

import common
import httpx

import agent.graph as graph_module
import agent.models as models
from agent.models import Profile, RequestInfo, Route, retry_wait, run_with_fallback
from agent.tools import tools
from router import ledger

models.BACKOFF, models.SLACK = 0.01, 0.0


class RateLimit(Exception):
    status_code = 429


class Server(Exception):
    status_code = 503


class Bad(Exception):
    status_code = 400


assert abs(retry_wait(RateLimit("Please try again in 1.215s. Limit 8000"), 0) - 1.215) < 1e-9
assert abs(retry_wait(RateLimit("Please try again in 850ms"), 0) - 0.85) < 1e-9
assert retry_wait(RateLimit("Please try again in 120s"), 0) is None
assert retry_wait(RateLimit("slow down"), 1) == 0.02
assert retry_wait(Server("x"), 1) == 0.02 and retry_wait(TimeoutError(), 0) == 0.01
assert retry_wait(httpx.ConnectError("no"), 0) == 0.01
assert retry_wait(Bad("bad"), 0) is None and retry_wait(ValueError("x"), 0) is None
error = RateLimit("limit")
error.response = type("Response", (), {"headers": {"retry-after": "3"}})()
assert retry_wait(error, 0) == 3
print("wait times: ok")


async def go(plan):
    """plan: {model: [errors to raise, after which it succeeds]}"""
    calls = []

    async def attempt(candidate):
        name = candidate.profile.id
        calls.append(name)
        if plan[name]:
            raise plan[name].pop(0)
        return name

    result = await run_with_fallback([Route(None, Profile("fake", id=name)) for name in plan], attempt)
    return result, calls


run = lambda plan: asyncio.run(go(plan))
assert run({"a": [RateLimit("try again in 0.01s")], "b": []}) == ("a", ["a", "a"])
assert run({"a": [Server("x")] * 3, "b": []}) == ("b", ["a", "a", "a", "b"])
assert run({"a": [RateLimit("try again in 120s")], "b": []}) == ("b", ["a", "b"])
assert run({"a": [Bad("key")], "b": []}) == ("b", ["a", "b"])
try:
    run({"a": [Bad("one")], "b": [Bad("two")]})
    raise SystemExit("should have failed")
except Bad as last:
    assert str(last) == "two"
print("retry, then the next model; the last error if all fail: ok")


def reply(model, messages, kwargs):
    if model.role == "first":
        raise Bad("down")
    return "reply from the second", []


graph_module.routes = lambda role, messages=(), tools=(): [
    Route(common.ScriptedModel(reply=reply, role=name), Profile("fake", id=name)) for name in ("first", "second")
]
graph = graph_module.build_graph(tools)
out = asyncio.run(graph.ainvoke({"messages": [{"role": "user", "content": "hi"}]}))
assert out["messages"][-1].content == "reply from the second"
print("in the graph a failing model falls back: ok")

CATALOG = {"models": [
    {"id": "g/big", "provider": "groq", "model": "big", "price_in": 1, "price_out": 1, "answer_mode": "free"},
    {"id": "l/q", "provider": "ollama", "model": "q:8b", "price_in": 0, "price_out": 0, "answer_mode": "forced"}],
    "roles": {"default": ["g/big", "l/q"]}}
ledger.load_catalog = lambda: CATALOG
ledger.load_limits = lambda: {"providers": {}, "models": {}}
profiles = models.choices("main", RequestInfo(1, 10))
assert [p.id for p in profiles] == ["g/big", "l/q"] and profiles[1].model == "ollama:q:8b"
os.environ["GROQ_API_KEY"] = "x"
models._build.cache_clear()
assert [r.profile.id for r in models.routes("main", [])] == ["g/big", "l/q"]
os.environ["GROQ_API_KEY"] = ""
models._build.cache_clear()
assert [r.profile.id for r in models.routes("main", [])] == ["l/q"]
CATALOG["roles"]["default"] = ["g/big"]
try:
    models.routes("main", [])
    raise SystemExit("should have failed")
except ValueError as error:
    assert "GROQ_API_KEY" in str(error)
print("fallbacks come from the router; a model with no key is left out: ok")
