import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_DIR / "mcp_servers.json"


@asynccontextmanager
async def open_mcp_tools():
    """Connect to every server in mcp_servers.json and yield (tools, menu).

    The menu is one short line per tool, shown to the model until it loads one.

    The connections stay open until the caller leaves the "async with" block,
    so a server keeps its state (such as an open browser page) between calls.
    """
    load_dotenv()
    servers = json.loads(CONFIG_FILE.read_text())
    settings = {}
    for name, server in list(servers.items()):
        # "env_from" names secrets to hand to the server, read from .env
        keys = server.pop("env_from", [])
        missing = [key for key in keys if not os.getenv(key)]
        if missing:
            print(f"Skipping MCP server {name}: {', '.join(missing)} is not set in .env")
            del servers[name]
            continue
        if keys:
            server["env"] = {key: os.environ[key] for key in keys}

        # "only" and "menu" are our own settings, so take them out before connecting
        settings[name] = (server.pop("only", None), server.pop("menu", {}))
        if server["transport"] == "stdio":
            # So that relative paths such as ./workspace start at the project folder
            server.setdefault("cwd", PROJECT_DIR)

    client = MultiServerMCPClient(servers)
    # The stack remembers every session opened, and closes them all at the end
    async with AsyncExitStack() as stack:
        tools, menu = [], {}
        for name, (only, summaries) in settings.items():
            session = await stack.enter_async_context(client.session(name))
            for tool in await load_mcp_tools(session):
                if only is not None and tool.name not in only:
                    continue
                if tool.name in menu:
                    raise ValueError(f"Two MCP servers both have a tool called {tool.name}")
                tools.append(tool)
                menu[tool.name] = summaries.get(tool.name) or _summary(tool.description)
        yield tools, menu


def _summary(description: str) -> str:
    """First sentence of a tool's description, at most 100 characters."""
    return " ".join(description.split()).split(". ")[0][:100]
