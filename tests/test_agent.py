"""The real graph, tools and endpoint with a fake model: items, saving, Sources, both reply modes."""
import asyncio
import contextvars
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import common
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

import agent.graph as graph_module
import agent.picks as picks
import agent.tools.general.page as page_module
import agent.tools.general.search as search_module
import main
from agent import models, refs
from agent.tools import tools

PAGE = common.events_page("Alpha", "Beta", "Gamma")
common.finder.download = lambda url: PAGE
search_module.search = lambda query, provider="": [
    {"title": "Download Python", "url": "https://www.python.org/downloads/", "snippet": "s"},
    {"title": "Other", "url": "https://other.test/x", "snippet": "s"},
]
real_force_json = picks.force_json
picks.force_json = lambda model, schema: model.bind(format=schema)  # so the fake can see the schema

MODE = {"tool": "find_events", "reply": "good", "next": "none", "then": "get_current_time", "then_args": {}}
seen = {}


def reply(model, messages, kwargs):
    last = str(messages[-1].content)
    if "Now call " in last:
        return "", [common.call(MODE["then"], MODE["then_args"], "c2")]
    if last.startswith(common.PICK_NOTES):
        seen["note"], messages = last, messages[:-1]
    if "format" in kwargs:  # the forced reply
        seen.update(schema=kwargs["format"], tool_text=messages[-1].content, picker_tools=model.tool_names)
        seen["answers"] = seen.get("answers", 0) + 1
        numbers = kwargs["format"]["properties"]["picks"]["items"]["enum"]
        if MODE["reply"] == "broken":
            return '{"picks": [', []
        return json.dumps({"picks": [numbers[1], numbers[1]], "comment": "Good one.", "next": MODE["next"]}), []
    if isinstance(messages[-1], ToolMessage):
        numbers = re.findall(r"^\[(\d+)\]", messages[-1].content, re.M)
        if MODE.get("free") and numbers:
            return f"- [{numbers[1]}]\n- [{numbers[1]}]\n- [{numbers[2]}], [{numbers[0]}, 999]\nNice. Source [999]", []
        if MODE.get("cite"):
            first = re.search(r"\[(\d+)\]", messages[-1].content).group(1)
            return f"Python is at version 3 [{first}]. Not a source: [999].", []
        return "plain model reply", []
    args = {"find_events": {"city": "Toronto", "when": "today"}, "web_search": {"query": "python"}}
    return "", [common.call(MODE["tool"], args.get(MODE["tool"]))]


common.use_model(graph_module, reply)
main.app.state.graph = graph_module.build_graph(tools)
assert "answer" not in main.app.state.graph.get_graph().nodes
client = TestClient(main.app)  # no lifespan, so no MCP servers or scheduler


def ask(stream):
    messages = [{"role": "user", "content": "events"}]
    response = client.post("/v1/chat/completions", json={"model": "local-agent", "messages": messages, "stream": stream})
    if not stream:
        return response.json()["choices"][0]["message"]["content"]
    lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: {")]
    return "".join(json.loads(line)["choices"][0]["delta"].get("content") or "" for line in lines)


for stream in (False, True):
    text = ask(stream)
    assert text.count("**Beta**") == 1 and "Alpha" not in text and "picks" not in text, text
    assert "https://x.test/Beta)" in text
assert "x.test" not in seen["tool_text"] and seen["note"].startswith("Pick the numbers")
assert seen["picker_tools"] == [], "a hosted model must not get tools with a forced JSON reply"
print("forced: the model picks numbers, the code shows the items: ok")

MODE["reply"] = "broken"
text = ask(True)
assert all(f"**{name}**" in text for name in ("Alpha", "Beta", "Gamma")), text
print("a cut-off reply shows every item: ok")

MODE["tool"] = "get_current_time"
assert ask(True) == ask(False) == "plain model reply"
MODE["tool"] = "find_events"
common.finder.download = lambda url: b"<html></html>"
assert ask(True) == "plain model reply"
common.finder.download = lambda url: PAGE
print("no items: the model replies as usual: ok")

MODE.update(reply="good", next="get_current_time")
for stream in (False, True):
    seen["answers"] = 0
    text = ask(stream)
    assert "**Beta**" in text and text.endswith("Good one.\n\nplain model reply"), repr(text)
    assert seen["answers"] == 1
MODE.update(then="find_events", then_args={"city": "Toronto", "when": "today"})
seen["answers"] = 0
ask(False)
assert seen["answers"] == 2 and seen["schema"]["properties"]["next"]["enum"] == ["none"], seen
print("a further tool runs once, without going round in circles: ok")

MODE["next"] = "none"
shown = ask(False)
refs.begin()  # "save those" is a new request
assert common.save.save_items.invoke({"filename": "../../out.txt"}) == "Saved to out.txt."
saved = (common.save.WORKSPACE / "out.txt").read_text()
assert saved.count("**Beta**") == 1 and "Alpha" not in saved and saved.strip() in shown, saved
common.save.save_file.invoke({"filename": "note.txt", "text": "one\ntwo"})
assert (common.save.WORKSPACE / "note.txt").read_text() == "one\ntwo\n"
print("save_items writes what was shown, even in a follow-up; save_file writes text: ok")

MODE.update(tool="web_search", cite=True)
for stream in (False, True):
    text = ask(stream)
    assert text.count("Sources:") == 1 and text.count("](https://www.python.org/downloads/)") == 1, text
    assert "other.test" not in text and "[999]" in text, text
page_module.download = lambda url: b"<html><body><p>Some readable text about Python releases.</p></body></html>"
refs.begin()
result = search_module.web_search.invoke({"query": "python"})
number = int(re.search(r"\[(\d+)\]", result).group(1))
page_module.read_page.invoke({"page": str(number)})
footer = refs.sources_footer("An answer with no citation.")
assert f"[{number}] [Download Python]" in footer and "other.test" not in footer, footer
refs.begin()
assert refs.sources_footer("An answer.") == ""
print("Sources lists what was cited and opened, with real links: ok")

# ---- free mode
os.environ["ANSWER_MODE"] = "free"
main.app.state.graph = graph_module.build_graph(tools)
MODE.update(tool="find_events", cite=False, free=True)
seen["answers"] = 0
for stream in (False, True):
    text = ask(stream)
    assert seen["answers"] == 0, "the forced reply must not be used"
    assert text.count("**Beta**") == 1 and "**Gamma**" in text and "**Alpha**" in text, text
    assert "[999]" in text and text.startswith("Events in Toronto"), text
assert "square brackets" in seen["note"]
MODE.update(tool="get_current_time", free=False)
assert ask(True) == "plain model reply"
os.environ["ANSWER_MODE"] = ""
print("free: cited items are filled in, once each: ok")


# ---- per-request state
async def one(tag, opened):
    refs.begin()
    source = refs.add(tag, f"[{tag}](https://{tag}.test)", data=f"https://{tag}.test", kind="source")
    item = refs.add(tag, f"**{tag} item**", kind="item")
    await asyncio.sleep(0.02)  # lets the other request run in between
    if opened:
        refs.link(source, opened=True)
    refs.remember_shown(tag, [item])
    await asyncio.sleep(0.02)
    return refs.sources_footer("nothing cited"), refs.as_text()


async def both():
    return await asyncio.gather(one("a", True), one("b", False))


(footer_a, text_a), (footer_b, text_b) = asyncio.run(both())
assert "a.test" in footer_a and "b.test" not in footer_a and footer_b == ""
assert "a item" in text_a and "b item" not in text_a and "b item" in text_b
print("two requests at once do not mix: ok")


async def parent():
    refs.begin()
    source = refs.add("s", "[S](https://s.test)", data="https://s.test", kind="source")

    async def child():  # like a sub-agent
        refs.link(source, opened=True)

    await asyncio.create_task(child())
    with ThreadPoolExecutor() as pool:  # like a tool running in a thread
        await asyncio.get_running_loop().run_in_executor(
            pool, contextvars.copy_context().run, lambda: refs.add("t", "**t**", kind="item"))
    return refs.sources_footer(""), len(refs._current().made)


footer, made = asyncio.run(parent())
assert "s.test" in footer and made == 2
print("sub-tasks and threads share the request's state: ok")

# ---- each provider gets what it understands, also when the model is wrapped
ollama = ChatOllama(model="q").bind_tools([common.save.save_file]).with_config(tags=["role:main"])
hosted = ChatOpenAI(model="m", api_key="k", base_url="http://x").with_config(tags=["a"])
assert "format" in real_force_json(ollama, {"type": "object"}).kwargs
assert "response_format" in real_force_json(hosted, {"type": "object"}).kwargs
assert isinstance(models.note(ollama, "n"), ToolMessage) and isinstance(models.note(hosted, "n"), HumanMessage)
assert models.add_tags(real_force_json(ollama, {}), "nostream").config["tags"] == ["role:main", "nostream"]
print("forced JSON, notes and tags suit each provider: ok")
