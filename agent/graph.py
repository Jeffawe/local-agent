import operator
import os
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.answer import answer_with_cards, latest_results, next_step_note
from agent.tools.loader import make_load_tool

load_dotenv()  # reads your private settings from .env

MODEL = "qwen3:8b"

# reasoning=False turns off the model's "thinking" step, which is slow on this machine
# num_ctx is how many tokens the model can hold at once; web pages need the room
llm = ChatOllama(model=MODEL, reasoning=False, num_ctx=8192)

# Standing instructions, sent with every request
SYSTEM_PROMPT = """You are a helpful assistant with tools.
- When you search, prefer official sources. Snippets can be out of date, so open the page with read_page before stating versions, dates or prices.
- File tools work inside your own folder. Give paths such as notes.txt, with no folder in front.
- Search results are numbered. Refer to a result by its number in square brackets, like [2], and never write out links: they are added for you. To open a result, give its number to read_page.
- After saving or scheduling something, confirm it in one or two sentences."""

city = os.getenv("USER_LOCATION")
if city:
    SYSTEM_PROMPT += f"\n- The user is in {city}. For anything local, put {city} in the search instead of words like 'near me'."
else:
    SYSTEM_PROMPT += "\n- You do not know where the user is. For anything local, ask for their city before searching."

LOAD_TOOL_PROMPT = "Before calling any tool listed in load_tool, load it with load_tool."

# Up to this many MCP tools are simply bound; above it they go on load_tool's menu.
# qwen3:8b failed with the menu in testing, and a few tools cost little context.
MENU_THRESHOLD = 10


class AgentState(MessagesState):  # already has "messages"
    # Names of the MCP tools asked for so far; new names get appended
    loaded: Annotated[list[str], operator.add]
    # Filled in by the answer step: the tool still needed, or "none"
    next_tool: str


# A function, because MCP tools are only known once the app has started
def build_graph(tools, mcp_tools=(), menu=None):
    use_menu = len(mcp_tools) > MENU_THRESHOLD
    # Shown to the model on every turn
    always = [*tools, make_load_tool(menu)] if use_menu else [*tools, *mcp_tools]
    on_request = list(mcp_tools) if use_menu else []

    # What both model calls send: the same tools and messages, so Ollama's cache is reused
    def prepare(state: AgentState):
        loaded = state.get("loaded", [])
        active = always + [t for t in on_request if t.name in loaded]
        # Tells the model which tools it can use on this turn
        # Added to each request only; it is not saved in the state
        prompt = f"{SYSTEM_PROMPT}\n- {LOAD_TOOL_PROMPT}" if use_menu else SYSTEM_PROMPT
        messages = [SystemMessage(prompt), *state["messages"]]
        return llm.bind_tools(active), messages, [t.name for t in active]

    # A node: takes the current state, returns what to change in it
    async def call_model(state: AgentState):
        model, messages, _ = prepare(state)
        # Straight after the answer step, say what is left to do
        next_tool = state.get("next_tool", "none")
        last = state["messages"][-1]
        if next_tool != "none" and isinstance(last, AIMessage) and not last.tool_calls:
            messages.append(next_step_note(next_tool))
        return {"messages": [await model.ainvoke(messages)]}

    # Used instead of call_model when a tool has just returned cards
    async def answer(state: AgentState):
        model, messages, names = prepare(state)
        results = latest_results(state["messages"])
        # One hand-back per request, so that it cannot go round in circles
        if "next_tool" in state:
            names = []
        reply, next_tool = await answer_with_cards(model, messages, results, names)
        return {"messages": [reply], "next_tool": next_tool}

    def after_tools(state: AgentState):
        return "answer" if latest_results(state["messages"]) else "model"

    def after_answer(state: AgentState):
        return END if state["next_tool"] == "none" else "model"

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    # The tool node can run every tool, whether the model has loaded it or not
    builder.add_node("tools", ToolNode([*always, *on_request]))
    builder.add_edge(START, "model")
    # Goes to "tools" if the reply requests a tool, otherwise ends
    # The mappings and line breaks are for the LangGraph Visualizer extension
    builder.add_conditional_edges(
        "model",
        tools_condition,
        {"tools": "tools", END: END},
    )
    builder.add_node("answer", answer)
    builder.add_conditional_edges(
        "tools",
        after_tools,
        {"model": "model", "answer": "answer"},
    )
    builder.add_conditional_edges(
        "answer",
        after_answer,
        {"model": "model", END: END},
    )
    return builder.compile()




