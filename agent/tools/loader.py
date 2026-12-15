from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import Command


def make_load_tool(menu: dict[str, str]):
    """Build load_tool, with the menu written into its description."""
    lines = "\n".join(f"- {name}: {summary}" for name, summary in menu.items())
    description = (
        "Make one of the tools below available. You must load a tool before "
        f"you can use it.\n{lines}"
    )

    @tool(description=description)
    def load_tool(name: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        if name in menu:
            loaded, text = [name], f"{name} is now available. Call it to do the task."
        else:
            loaded, text = [], f"There is no tool called {name}."

        # A Command changes the graph state: record the name and answer the call
        return Command(update={
            "loaded": loaded,
            "messages": [ToolMessage(text, tool_call_id=tool_call_id)],
        })

    return load_tool
