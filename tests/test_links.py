"""Found items keep their links however the reply comes about: after another tool,
through a sub-agent, or retyped by the model. Streamed and not."""
import json
import os
import re

import common
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage

import agent.graph as graph_module
import agent.subagents as subagents
import main
from agent import refs
from agent.tools import tools

common.finder.download = lambda url: common.events_page("Alpha", "Beta")
MODE = {"case": ""}
SUB_COMMENT = "SUBAGENT-ONLY comment"
read = {}


def reply(model, messages, kwargs):
    noted = str(messages[-1].content).startswith("Sub-agents found these items: ")
    if str(messages[-1].content).startswith(common.PICK_NOTES):
        messages = messages[:-1]
    last, case = messages[-1], MODE["case"]
    if "response_format" in kwargs:  # the sub-agent's forced pick
        numbers = kwargs["response_format"]["json_schema"]["schema"]["properties"]["picks"]["items"]["enum"]
        return json.dumps({"picks": numbers, "comment": SUB_COMMENT, "next": "none"}), []
    find = common.call("find_events", {"city": "Toronto", "when": "today"}, "e1")
    if model.role == "events" or (case == "another tool" and not isinstance(last, ToolMessage)):
        return "", [find]
    if not isinstance(last, ToolMessage):
        return "", [common.call("delegate", {"task": "events", "role": "events"}, "d1")]
    results = [str(m.content) for m in messages if isinstance(m, ToolMessage)]
    read["main"], read["noted"] = results[0], noted
    if case == "two parts" and len(results) == 1:  # the parts one after the other
        return "", [common.call("get_current_time", id="t1")]
    if case == "another tool" and last.name == "find_events":
        return "", [common.call("get_current_time", id="t1")]  # something else before answering
    numbers = re.findall(r"\[(\d+)\]", results[0])[:2]
    if case == "retyped":
        return "| Alpha | Hall |\n| Beta | Hall |", []
    if case == "copied":  # copies the sub-agent's whole line
        return "\n".join(line for line in results[0].splitlines() if line.startswith("- [")), []
    return "Here:\n" + "\n".join(f"- [{n}]" for n in numbers), []


common.use_model(graph_module, reply)
main.app.state.graph = graph_module.build_graph([*tools, subagents.make_delegate(tools)])
client = TestClient(main.app)


def ask(case, stream):
    MODE["case"] = case
    body = {"model": "local-agent", "messages": [{"role": "user", "content": "events"}], "stream": stream}
    response = client.post("/v1/chat/completions", json=body)
    if not stream:
        return response.json()["choices"][0]["message"]["content"]
    lines = [line[6:] for line in response.text.splitlines() if line.startswith("data: {")]
    return "".join(json.loads(line)["choices"][0]["delta"].get("content") or "" for line in lines)


def check(text):
    assert text.count("](https://x.test/Alpha)") == 1 and text.count("](https://x.test/Beta)") == 1, text
    assert not re.search(r"^- \[\d+\]\s*$", text, re.M), text


for stream in (False, True):
    os.environ["ANSWER_MODE"] = "free"
    text = ask("another tool", stream)
    check(text)
    assert "Links:" not in text, text
    os.environ["ANSWER_MODE"] = ""
print("links survive another tool call before the answer: ok")

for stream in (False, True):
    text = ask("cited", stream)
    check(text)
    assert "x.test" not in read["main"] and re.search(r"\[\d+\] Alpha", read["main"]), read["main"]
    assert SUB_COMMENT not in text and "Links:" not in text, text
print("a sub-agent reports numbers, the main reply gets the cards, sub-agent text stays out: ok")

assert read["noted"]
text = ask("two parts", False)
check(text)
assert read["noted"], "the note should last until the reply"
os.environ["ANSWER_MODE"] = "free"
text = ask("another tool", False)
os.environ["ANSWER_MODE"] = ""
assert not read["noted"]  # no sub-agent, so not this note
print("after a sub-agent the main model is told to write only numbers, in free text: ok")

for stream in (False, True):
    text = ask("copied", stream)
    check(text)
    assert " | " not in text, text
print("a copied line becomes one card: ok")

for stream in (False, True):
    text = ask("retyped", stream)
    check(text)
    assert "| Alpha | Hall |" in text and "Links:" in text, text
print("a reply that retypes the items still gets a Links list: ok")

# ---- the billed cost is kept, and the estimate counts the tool definitions
from agent import models

client_model = models.OpenRouterChat(model="m", api_key="k", base_url="http://x")
chunk = {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, "cost": 0.0123}}
from langchain_core.messages import AIMessage, AIMessageChunk

converted = client_model._convert_chunk_to_generation_chunk(chunk, AIMessageChunk, {})
assert models.billed_cost(converted.message) == 0.0123, converted.message.response_metadata
assert models.billed_cost(AIMessage("x", response_metadata={"token_usage": {"cost": 0.5}})) == 0.5
assert models.billed_cost(AIMessage("x")) is None
assert models.measure([], tools).chars > 2000 and models.measure([]).chars == 0
print("billed cost is read from plain and streamed replies; tools are in the estimate: ok")
