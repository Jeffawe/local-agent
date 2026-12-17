"""delegate: parts of a request go to sub-agents, which run at the same time."""
import asyncio
import os
import re
import time

import common
from langchain_core.messages import ToolMessage

import agent.graph as graph_module
import agent.subagents as subagents
import agent.tools.general.search as search_module
from agent import refs
from agent.tools import tools
from agent.tools.scheduling.tasks import task_tools

common.finder.download = lambda url: common.events_page("Alpha")
search_module.search = lambda query, provider="": [{"title": "Python", "url": "https://www.python.org/downloads/", "snippet": "s"}]
os.environ["ANSWER_MODE"] = "free"  # the fake sub-agent answers in plain text after items

MODE = {"fail": False, "slow": False, "both": False, "parts": ["research", "events"]}
seen = {}


def reply(model, messages, kwargs):
    if str(messages[-1].content).startswith(common.PICK_NOTES):
        messages = messages[:-1]
    last = messages[-1]
    seen.setdefault(model.role, {"tools": model.tool_names, "system": messages[0].content})
    if model.role == "main":
        results = [m.content for m in messages if isinstance(m, ToolMessage)]
        if results:
            return "COMBINED: " + " || ".join(results), []
        return "", [common.call("delegate", {"task": f"part {i}", "role": role}, f"d{i}") for i, role in enumerate(MODE["parts"])]
    if MODE["both"]:
        time.sleep(1)
    if model.role == "research":
        if isinstance(last, ToolMessage):
            number = re.search(r"\[(\d+)\]", last.content).group(1)
            return f"Python 3 [{number}]", []
        return "", [common.call("web_search", {"query": "python"}, "s1")]
    if model.role == "events":
        if MODE["fail"]:
            raise RuntimeError("model down")
        if MODE["slow"]:
            time.sleep(2)
        if isinstance(last, ToolMessage):
            return "Found events", []
        return "", [common.call("find_events", {"city": "Toronto", "when": "today"}, "e1")]
    return "done by " + model.role, []


common.use_model(graph_module, reply)
graph = graph_module.build_graph([*tools, subagents.make_delegate(tools)])


async def run():
    refs.begin()
    start = time.time()
    state = await graph.ainvoke({"messages": [{"role": "user", "content": "two things"}]}, {"recursion_limit": 10})
    text = refs.reply_text(state["messages"])
    return text + refs.sources_footer(text), time.time() - start


text, _ = asyncio.run(run())
assert "Python 3 [" in text and "Sources:" in text and "python.org" in text, text
assert "delegate" in seen["main"]["tools"]
assert set(seen["research"]["tools"]) == {"web_search", "read_page"}
assert set(seen["events"]["tools"]) == {"find_events", "read_events"}
print("two parts are delegated, sub-agents have only their own tools, citations reach Sources: ok")

MODE["fail"] = True
text, _ = asyncio.run(run())
assert "events sub-agent failed: RuntimeError: model down" in text and "Python 3 [" in text, text
MODE.update(fail=False, slow=True)
os.environ["SUBAGENT_TIMEOUT"] = "0.5"
text, _ = asyncio.run(run())
assert "did not finish in" in text and "Python 3 [" in text, text
print("a failing or slow sub-agent returns text, the other still reports: ok")

MODE.update(slow=False, both=True)
os.environ["SUBAGENT_TIMEOUT"] = "30"
_, took = asyncio.run(run())
assert took < 3.0, took  # one takes 2s (two 1s calls); one after the other would take 4s
print("sub-agents run at the same time: ok")

MODE.update(both=False, parts=["general", "general", "general"])
text, _ = asyncio.run(run())
assert text.count("done by general") == 3, text
assert "delegate" not in seen["general"]["tools"] and {"web_search", "save_items", "find_events"} <= set(seen["general"]["tools"])
assert "sub-agent" not in seen["general"]["system"], "general adds no instructions"
delegate = subagents.make_delegate([*tools, *task_tools])
seen.clear()
assert asyncio.run(delegate.ainvoke({"task": "x", "role": "general"})) == "done by general"
assert "schedule_task" in seen["general"]["tools"]
print("general sub-agents have every tool but delegate; three can run in one turn: ok")
