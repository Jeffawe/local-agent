"""Which model makes each call: the model router.

route(role, messages) is asked before every model call. It returns the model and a
profile that says how to work with it. The picking is done by the router/ folder
(its catalog of models and its checks, such as cost). This file builds the clients.
Providers that can be picked: ollama, groq, openrouter.
Every model call is written to the ledger (router/ledger.py): role, model, seconds, tokens, cost.
"""
import logging
import os
import time
from dataclasses import dataclass
from functools import cache

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from router import ledger
from router.pick import choose

load_dotenv()


@dataclass(frozen=True)
class Profile:
    """What the router decided for one call."""
    model: str  # provider:model, such as ollama:qwen3:8b
    # How the reply after a tool returns items works: "forced" (a JSON reply that picks
    # numbers, for weaker models) or "free" (the model cites [n], for stronger ones)
    answer_mode: str = "forced"
    id: str = ""  # the router's catalog id, such as local/qwen3-8b, for the call log


@dataclass(frozen=True)
class RequestInfo:
    """What the router is told about the request, besides the role."""
    messages: int  # how many messages are being sent
    chars: int  # how long they are together, in characters (about 4 per token)


def measure(messages) -> RequestInfo:
    return RequestInfo(len(messages), sum(len(str(m.content)) for m in messages))


@dataclass(frozen=True)
class Route:
    model: object  # the client to call
    profile: Profile


# Groq and OpenRouter both speak the OpenAI protocol: only the address and key differ
OPENAI_STYLE = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def choice(role: str, request: RequestInfo) -> Profile:
    """Asks the router/ folder which model to use for this call."""
    picked = choose(role, request.chars)
    return Profile(f"{picked.provider}:{picked.model}", picked.answer_mode, picked.id)


@cache  # one client per setting, so each role does not rebuild it
def _build(setting: str):
    provider, _, name = setting.partition(":")
    if not name:
        raise ValueError(f'Model setting "{setting}" should look like ollama:qwen3:8b')
    if provider == "ollama":
        # reasoning=False turns off the model's "thinking" step, which is slow on this machine
        # num_ctx is how many tokens the model can hold at once; web pages need the room
        return ChatOllama(model=name, reasoning=False, num_ctx=8192, callbacks=[CALLS])
    if provider in OPENAI_STYLE:
        base_url, key_name = OPENAI_STYLE[provider]
        key = os.getenv(key_name)
        if not key:
            raise ValueError(f"{key_name} is not set in .env (needed for {setting})")
        return ChatOpenAI(model=name, base_url=base_url, api_key=key, callbacks=[CALLS])
    raise ValueError(f'Unknown provider "{provider}". Use ollama, groq or openrouter.')


def route(role: str, messages=()) -> Route:
    profile = choice(role, measure(messages))
    return Route(_build(profile.model), profile)


def answer_mode(profile: Profile) -> str:
    """ANSWER_MODE in .env, if set, overrides what the router says (handy for testing)."""
    override = os.getenv("ANSWER_MODE", "").lower()
    return override if override in ("forced", "free") else profile.answer_mode


def _unwrap(model):
    # bind_tools and with_config wrap the model, so look through to the one inside
    while hasattr(model, "bound"):
        model = model.bound
    return model


def force_json(model, schema: dict):
    """Make the model's reply fit this JSON schema. Each provider asks for it its own way."""
    if isinstance(_unwrap(model), ChatOllama):
        return model.bind(format=schema)
    return model.bind(response_format={"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}})


def add_tags(model, *tags: str):
    """with_config replaces a model's tags, so this adds to them instead."""
    config = getattr(model, "config", None) or {}
    return model.with_config(tags=[*config.get("tags", []), *tags])


def note(model, text: str):
    """A short instruction added to one request only. Ollama's template adds "/no_think" to
    the last user message only, so a new user message would change the earlier text and
    Ollama would have to read it all again: a tool message avoids that. Other providers
    only accept a tool message that answers a tool call, so they get a user message."""
    if isinstance(_unwrap(model), ChatOllama):
        return ToolMessage(text, tool_call_id="note")
    return HumanMessage(text)


class CallLog(BaseCallbackHandler):
    """Records every model call in the ledger, and prints one line for it."""

    def __init__(self):
        self.started = {}
        self.log = logging.getLogger("agent.calls")
        if not self.log.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self.log.addHandler(handler)
            self.log.setLevel(logging.INFO)

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, **kwargs):
        sent = sum(len(str(m.content)) for m in messages[0])
        self.started[run_id] = (time.time(), tags or [], sent)

    def _write(self, run_id, tokens_in=None, tokens_out=None, tool_calls=0, error=""):
        start, tags, _ = self.started.pop(run_id, (time.time(), [], 0))
        tag = lambda prefix: next((t[len(prefix):] for t in tags if t.startswith(prefix)), "")
        role, model_id = tag("role:"), tag("model:")
        seconds = round(time.time() - start, 1)
        try:
            ledger.record(role, model_id, tokens_in, tokens_out, seconds, error=error)
        except Exception as problem:  # a ledger problem must not stop the answer
            self.log.warning("ledger: could not record a call: %s", problem)
        self.log.info(f"model call: role={role} model={model_id} seconds={seconds} tokens_in={tokens_in} "
                      f"tokens_out={tokens_out} tool_calls={tool_calls}" + (f" error={error}" if error else ""))

    def on_llm_end(self, response, *, run_id, **kwargs):
        message = response.generations[0][0].message
        usage = getattr(message, "usage_metadata", None) or {}
        self._write(run_id, usage.get("input_tokens"), usage.get("output_tokens"),
                    len(getattr(message, "tool_calls", []) or []))

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._write(run_id, error=f"{type(error).__name__}: {error}"[:200])


CALLS = CallLog()
