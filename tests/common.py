"""Shared by the tests. Import this first: it keeps them away from your settings and data.

Nothing here calls a model or the network: the model and the web pages are fakes.
"""
import json
import os
import re
import sys
import tempfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Set before anything loads .env, which does not replace values already set
os.environ["ROUTER_FORCE"] = ""
os.environ["ANSWER_MODE"] = ""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

import agent.history as history
import agent.tools.general.save as save
import agent.tools.specific.finder as finder
from agent.models import Profile, Route
from router import ledger

TEMP = Path(tempfile.mkdtemp())
ledger.DB_PATH = TEMP / "ledger.db"
history.DB_PATH = TEMP / "notes.db"
save.WORKSPACE = TEMP / "workspace"

TODAY = date.today().isoformat()
# the notes added to a request to say how to reply with items
PICK_NOTES = ("Pick the numbers", "Show the items", "Sub-agents found these")


def events_page(*names) -> bytes:
    events = [
        {"@type": "Event", "name": name, "startDate": TODAY, "url": f"https://x.test/{name}?ref=1",
         "location": {"name": "Hall", "address": {"addressLocality": "Toronto"}}}
        for name in names
    ]
    return f"<html><script type='application/ld+json'>{json.dumps(events)}</script></html>".encode()


def call(name, args=None, id="c1"):
    return {"name": name, "args": args or {}, "id": id}


class ScriptedModel(BaseChatModel):
    """A fake model: reply(model, messages, kwargs) returns (text, tool calls)."""
    reply: object
    role: str = ""
    tool_names: list = []

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tool_names": [t.name for t in tools]})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text, calls = self.reply(self, messages, kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(text, tool_calls=calls))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        text, calls = self.reply(self, messages, kwargs)
        chunks = [{"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i} for i, c in enumerate(calls)]
        for piece in re.findall(r".{1,5}", text, re.S) or [""]:
            chunk = ChatGenerationChunk(message=AIMessageChunk(piece, tool_call_chunks=chunks))
            chunks = []
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


def use_model(graph_module, reply):
    """Every model call in graphs from this module goes to the fake."""
    graph_module.routes = lambda role, messages=(), tools=(): [Route(ScriptedModel(reply=reply, role=role), Profile("fake"))]
