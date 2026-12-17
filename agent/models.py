"""Which model makes each call: the model router.

routes(role, messages) is asked before every model call. It returns the models to try, in order,
each with a
profile that says how to work with it. The picking is done by the router/ folder
(its catalog of models and its checks, such as cost). This file builds the clients.
Providers that can be picked: ollama, groq, openrouter.
Every model call is written to the ledger (router/ledger.py): role, model, seconds, tokens, cost.
"""
import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import cache

import httpx
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from router import ledger
from router.pick import choose

load_dotenv()

CALLS_LOG = logging.getLogger("agent.calls")


@dataclass(frozen=True)
class Profile:
    """What the router decided for one call."""
    model: str  # provider:model, such as ollama:qwen3:8b
    # How the reply after a tool returns items works: "forced" (a JSON reply that picks
    # numbers, for weaker models) or "free" (the model cites [n], for stronger ones)
    answer_mode: str = "forced"
    id: str = ""  # the router's catalog id, such as local/qwen3-8b, for the call log
    context: int = 8192  # how many tokens the model can hold at once


@dataclass(frozen=True)
class RequestInfo:
    """What the router is told about the request, besides the role."""
    messages: int  # how many messages are being sent
    chars: int  # how long they are together, in characters (about 4 per token)


def measure(messages, tools=()) -> RequestInfo:
    # The tool definitions are sent with every request, and are often most of it
    chars = sum(len(str(m.content)) for m in messages)
    chars += sum(len(json.dumps(convert_to_openai_tool(t))) for t in tools)
    return RequestInfo(len(messages), chars)


@dataclass(frozen=True)
class Route:
    model: object  # the client to call
    profile: Profile


# Groq and OpenRouter both speak the OpenAI protocol: only the address and key differ
OPENAI_STYLE = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def choices(role: str, request: RequestInfo) -> list[Profile]:
    """Asks the router/ folder which models to use for this call: the first choice, then
    the ones to try if it fails."""
    picked = choose(role, request.chars)
    profiles = []
    for model_id in [picked.id, *picked.fallbacks]:
        entry = ledger.find_model(model_id)
        profiles.append(Profile(f"{entry['provider']}:{entry['model']}", entry["answer_mode"], entry["id"],
                                entry.get("context", 8192)))
    return profiles


class OpenRouterChat(ChatOpenAI):
    """OpenRouter says what it billed for each call. LangChain keeps that for a plain reply
    but drops it from a streamed one, so it is picked up here."""

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        result = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        cost = (chunk.get("usage") or {}).get("cost")
        if result is not None and cost is not None:
            result.message.response_metadata["cost"] = cost
        return result


def billed_cost(message) -> float | None:
    """What the provider says the call cost, if it says. Otherwise the ledger works it out."""
    metadata = getattr(message, "response_metadata", None) or {}
    cost = metadata.get("cost")
    return cost if cost is not None else (metadata.get("token_usage") or {}).get("cost")


@cache  # one client per setting, so each role does not rebuild it
def _build(setting: str, context: int = 8192):
    provider, _, name = setting.partition(":")
    if not name:
        raise ValueError(f'Model setting "{setting}" should look like ollama:qwen3:8b')
    if provider == "ollama":
        # reasoning=False turns off the model's "thinking" step, which is slow on this machine
        # num_ctx: Ollama holds only this many tokens, so it must match what the router was told
        return ChatOllama(model=name, reasoning=False, num_ctx=context, callbacks=[CALLS])
    if provider in OPENAI_STYLE:
        base_url, key_name = OPENAI_STYLE[provider]
        key = os.getenv(key_name)
        if not key:
            raise ValueError(f"{key_name} is not set in .env (needed for {setting})")
        # max_retries=0: retrying is done by run_with_fallback, so that each try is in the ledger
        client = OpenRouterChat if provider == "openrouter" else ChatOpenAI
        # stream_usage: ask for the token counts on streamed replies too
        return client(model=name, base_url=base_url, api_key=key, max_retries=0, stream_usage=True, callbacks=[CALLS])
    raise ValueError(f'Unknown provider "{provider}". Use ollama, groq or openrouter.')


def routes(role: str, messages=(), tools=()) -> list[Route]:
    """The models to try for this call, in order. The first is the router's choice.
    A model that cannot be built (for example, no key in .env) is left out, so the next
    one is used. Only when none can be built is the error raised."""
    found, first_error = [], None
    for profile in choices(role, measure(messages, tools)):
        try:
            found.append(Route(_build(profile.model, profile.context), profile))
        except ValueError as error:
            first_error = first_error or error
            CALLS_LOG.warning("%s left out: %s", profile.id, error)
    if not found:
        raise first_error
    return found


MAX_TRIES = 3  # tries on one model before the next one
MAX_WAIT = 10.0  # seconds. A rate limit that asks for longer means: use another model
BACKOFF = 1.0  # seconds, times the try number, for a server error or a time-out
SLACK = 0.2  # seconds added to the wait a provider asks for


def retry_wait(error: Exception, tries: int) -> float | None:
    """Seconds to wait before trying the same model again, or None if another model is better."""
    status = getattr(error, "status_code", None)
    if status == 429:
        headers = getattr(getattr(error, "response", None), "headers", None)
        text = str(error)
        if headers is not None and headers.get("retry-after"):
            wait = float(headers["retry-after"])
        elif found := re.search(r"try again in ([\d.]+)\s*(ms|s)", text):
            wait = float(found.group(1)) / (1000 if found.group(2) == "ms" else 1)
        else:
            wait = BACKOFF * (tries + 1)
        return wait + SLACK if wait <= MAX_WAIT else None
    transient = (status is not None and status >= 500) or status == 408
    transient = transient or isinstance(error, (TimeoutError, ConnectionError, httpx.TransportError))
    transient = transient or type(error).__name__ in ("APITimeoutError", "APIConnectionError")
    return BACKOFF * (tries + 1) if transient else None


async def run_with_fallback(candidates: list[Route], attempt):
    """attempt(route) makes one model call. A model that is rate limited or having a bad moment
    is tried again after a short wait; if it keeps failing, the next model is used."""
    last = None
    for position, candidate in enumerate(candidates):
        for tries in range(MAX_TRIES):
            try:
                return await attempt(candidate)
            except Exception as error:
                last = error
                wait = retry_wait(error, tries)
                if wait is None or tries == MAX_TRIES - 1:
                    break
                CALLS_LOG.warning("%s failed (%s); trying again in %.1fs", candidate.profile.id, type(error).__name__, wait)
                await asyncio.sleep(wait)
        following = candidates[position + 1].profile.id if position + 1 < len(candidates) else None
        CALLS_LOG.warning("%s failed (%s: %s); %s", candidate.profile.id, type(last).__name__, str(last)[:120],
                          f"switching to {following}" if following else "no other model to try")
    raise last


def answer_mode(profile: Profile) -> str:
    """ANSWER_MODE in .env, if set, overrides what the router says (handy for testing)."""
    override = os.getenv("ANSWER_MODE", "").lower()
    return override if override in ("forced", "free") else profile.answer_mode


def _unwrap(model):
    # bind_tools and with_config wrap the model, so look through to the one inside
    while hasattr(model, "bound"):
        model = model.bound
    return model


def is_ollama(model) -> bool:
    return isinstance(_unwrap(model), ChatOllama)


def limit_reply(model, tokens: int):
    """Stops a local model that goes on writing. Hosted ones are left alone: their limit would
    also count the thinking they do first, and could leave an empty reply."""
    return model.model_copy(update={"num_predict": tokens}) if isinstance(model, ChatOllama) else model


def force_json(model, schema: dict):
    """Make the model's reply fit this JSON schema. Each provider asks for it its own way."""
    if is_ollama(model):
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
    if is_ollama(model):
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

    def _write(self, run_id, tokens_in=None, tokens_out=None, tool_calls=0, error="", cost=None):
        start, tags, _ = self.started.pop(run_id, (time.time(), [], 0))
        tag = lambda prefix: next((t[len(prefix):] for t in tags if t.startswith(prefix)), "")
        role, model_id = tag("role:"), tag("model:")
        seconds = round(time.time() - start, 1)
        try:
            ledger.record(role, model_id, tokens_in, tokens_out, seconds, cost=cost, error=error)
        except Exception as problem:  # a ledger problem must not stop the answer
            self.log.warning("ledger: could not record a call: %s", problem)
        self.log.info(f"model call: role={role} model={model_id} seconds={seconds} tokens_in={tokens_in} "
                      f"tokens_out={tokens_out} tool_calls={tool_calls}" + (f" error={error}" if error else ""))

    def on_llm_end(self, response, *, run_id, **kwargs):
        message = response.generations[0][0].message
        usage = getattr(message, "usage_metadata", None) or {}
        self._write(run_id, usage.get("input_tokens"), usage.get("output_tokens"),
                    len(getattr(message, "tool_calls", []) or []),
                    cost=billed_cost(message))

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._write(run_id, error=f"{type(error).__name__}: {error}"[:200])


CALLS = CallLog()
