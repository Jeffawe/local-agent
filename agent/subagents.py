"""Sub-agents: the main model hands a part of a request to a smaller agent with its own job.

The main model calls delegate(task, role). A sub-agent is the same loop as the main agent,
but with only the tools its role needs and the model the router picks for that role.
When the model calls delegate several times in one turn, the sub-agents run at the same time.
A sub-agent cannot delegate again, and its numbered results (refs) are shared with the request.
"""
import asyncio
import os
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent import refs
from agent.graph import build_graph

# role: (what it is for, its tools, its instructions)
# tools: names of the built-in tools it gets, or None for every tool the main agent has (except delegate)
# instructions: added to the standing prompt, or "" for none
SUBAGENTS = {
    "general": (
        "does any task, with the same tools as the main agent",
        None,
        "",
    ),
    "research": (
        "searches the web and reads pages to answer one question",
        ["web_search", "read_page"],
        "You are a research sub-agent. Do only the task you are given: search, open the best pages, "
        "and report what you found in a few sentences, citing results like [2].",
    ),
    "events": (
        "finds events in a city for a time period",
        ["find_events", "read_events"],
        "You are an events sub-agent. Do only the task you are given and report the events found.",
    ),
}

STEP_LIMIT = 12  # stops a sub-agent that keeps calling tools


def make_delegate(tools, mcp_tools=(), menu=None) -> StructuredTool:
    """Builds the delegate tool. tools and mcp_tools are what a "general" sub-agent gets."""
    tools = [tool for tool in tools if tool.name != "delegate"]  # a sub-agent cannot delegate
    by_name = {tool.name: tool for tool in tools}
    graphs = {}
    for role, (_, names, prompt) in SUBAGENTS.items():
        if names is None:
            graphs[role] = build_graph(tools, mcp_tools, menu, roles=(role, role), extra_prompt=("\n- " + prompt) if prompt else "",
                                      keeps_numbers=True)
        else:
            graphs[role] = build_graph([by_name[n] for n in names if n in by_name], roles=(role, role), extra_prompt="\n- " + prompt,
                                      keeps_numbers=True)
    # Fixed here, so the main model sees the real roles
    Role = Literal[tuple(SUBAGENTS)]

    class DelegateArgs(BaseModel):
        task: str = Field(description="What to do, complete on its own: the sub-agent cannot see this chat")
        role: Role = Field(description="Who should do it")

    async def delegate(task: str, role: str) -> tuple[str, dict | None]:
        timeout = float(os.getenv("SUBAGENT_TIMEOUT", "300"))
        try:
            state = await asyncio.wait_for(
                graphs[role].ainvoke(
                    {"messages": [{"role": "user", "content": task}]},
                    {"recursion_limit": STEP_LIMIT},
                ),
                timeout,
            )
        except asyncio.TimeoutError:
            return f"The {role} sub-agent did not finish in {timeout:.0f} seconds.", None
        except Exception as error:  # one sub-agent failing should not stop the others
            return f"The {role} sub-agent failed: {type(error).__name__}: {error}", None
        report = refs.reply_text(state["messages"])
        # The numbers of the items tell the main model's graph to say how to show them
        return report or f"The {role} sub-agent had nothing to report.", {"items": refs.cited(report)}

    roles = "; ".join(f"{role} {about}" for role, (about, _, _) in SUBAGENTS.items())
    return StructuredTool.from_function(
        coroutine=delegate,
        name="delegate",
        description=(
            "Hand one independent part of the request to a sub-agent. For a request with several "
            f"parts, call delegate once for each part in the same turn. Roles: {roles}."
        ),
        args_schema=DelegateArgs,
        response_format="content_and_artifact",
    )
