"""Which model makes each call: the model router.

For now every call goes to the local model. The logic that picks a model by role or
by request will go in choice(). Providers that can be picked: ollama, groq, openrouter.
"""
import os
from functools import cache

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

load_dotenv()

LOCAL = "ollama:qwen3:8b"

# Groq and OpenRouter both speak the OpenAI protocol: only the address and key differ
OPENAI_STYLE = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def choice(role: str) -> str:
    """The provider:model to use for this role. The router's logic will go here."""
    return LOCAL


@cache  # one client per setting, so each role does not rebuild it
def _build(setting: str):
    provider, _, name = setting.partition(":")
    if not name:
        raise ValueError(f'Model setting "{setting}" should look like ollama:qwen3:8b')
    if provider == "ollama":
        # reasoning=False turns off the model's "thinking" step, which is slow on this machine
        # num_ctx is how many tokens the model can hold at once; web pages need the room
        return ChatOllama(model=name, reasoning=False, num_ctx=8192)
    if provider in OPENAI_STYLE:
        base_url, key_name = OPENAI_STYLE[provider]
        key = os.getenv(key_name)
        if not key:
            raise ValueError(f"{key_name} is not set in .env (needed for {setting})")
        return ChatOpenAI(model=name, base_url=base_url, api_key=key)
    raise ValueError(f'Unknown provider "{provider}". Use ollama, groq or openrouter.')


def get_model(role: str):
    return _build(choice(role))


def force_json(model, schema: dict):
    """Make the model's reply fit this JSON schema. Each provider asks for it its own way."""
    if isinstance(model, ChatOllama):
        return model.bind(format=schema)
    return model.bind(response_format={"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}})
