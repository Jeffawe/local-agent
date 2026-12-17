"""One request through the real agent, with real models and web pages (slow, may cost money).

    venv/bin/python tests/real_run.py "What is happening in New York this weekend?"

Uses the models the router picks (ROUTER_FORCE in the environment pins one). No scheduling tools.
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import refs
from agent.graph import build_graph
from agent.mcp import open_mcp_tools
from agent.subagents import make_delegate
from agent.tools import tools


async def main(request):
    async with open_mcp_tools() as (mcp_tools, menu):
        graph = build_graph([*tools, make_delegate(tools, mcp_tools, menu)], mcp_tools, menu)
        start = time.time()
        refs.begin()
        state = await graph.ainvoke({"messages": [{"role": "user", "content": request}]}, {"recursion_limit": 14})
        for message in state["messages"]:
            for made in getattr(message, "tool_calls", []):
                print("TOOL CALL:", made["name"], made["args"])
        text = refs.reply_text(state["messages"])
        print(f"TOTAL {time.time() - start:.0f}s\n----- reply\n{text}{refs.sources_footer(text)}")


asyncio.run(main(sys.argv[1]))
