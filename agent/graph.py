import operator
import os
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.models import add_tags, answer_mode, route
from agent import refs
from agent.picks import answer_with_cards, latest_results, next_step_note, pick_note
from agent.tools.loader import make_load_tool

load_dotenv()  # reads your private settings from .env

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

DELEGATE_PROMPT = (
    "\n- When a request has several independent parts, call delegate once for each part in the same turn, "
    "then put the results together. Do simple things yourself."
)
LOAD_TOOL_PROMPT = "Before calling any tool listed in load_tool, load it with load_tool."

# Up to this many MCP tools are simply bound; above it they go on load_tool's menu.
# qwen3:8b failed with the menu in testing, and a few tools cost little context.
MENU_THRESHOLD = 10


class AgentState(MessagesState):  # already has "messages"
    # Names of the MCP tools asked for so far; new names get appended
    loaded: Annotated[list[str], operator.add]
    # Set by the picking reply: the tool still needed, or "none"
    next_tool: str


# A function, because MCP tools are only known once the app has started
def build_graph(tools, mcp_tools=(), menu=None, roles=("main", "answer"), extra_prompt=""):
    # roles: what the model router is asked for on a normal turn and on a turn that picks items
    # extra_prompt: more standing instructions, such as a sub-agent's job
    use_menu = len(mcp_tools) > MENU_THRESHOLD
    # Shown to the model on every turn
    always = [*tools, make_load_tool(menu)] if use_menu else [*tools, *mcp_tools]
    on_request = list(mcp_tools) if use_menu else []

    # What both model calls send: the same tools and messages, so Ollama's cache is reused
    def prepare(state: AgentState, role: str):
        loaded = state.get("loaded", [])
        active = always + [t for t in on_request if t.name in loaded]
        # Tells the model which tools it can use on this turn
        # Added to each request only; it is not saved in the state
        prompt = f"{SYSTEM_PROMPT}\n- {LOAD_TOOL_PROMPT}" if use_menu else SYSTEM_PROMPT
        prompt += extra_prompt
        if any(t.name == "delegate" for t in active):
            prompt += DELEGATE_PROMPT
        messages = [SystemMessage(prompt), *state["messages"]]
        chosen = route(role, messages)  # the model router decides which model, and how to work with it
        # The tags are for the call log
        model = chosen.model.bind_tools(active).with_config(tags=[f"role:{role}", f"model:{chosen.profile.model}"])
        return model, messages, [t.name for t in active], chosen.profile

    # A node: takes the current state, returns what to change in it
    async def call_model(state: AgentState):
        results = latest_results(state["messages"])  # items that a tool has just returned
        # The reply that picks the items is its own role, so the router can give it another model
        model, messages, names, profile = prepare(state, roles[1] if results else roles[0])
        how = answer_mode(profile)
        update = {}

        # Straight after the picking reply, say what is left to do
        next_tool = state.get("next_tool", "none")
        last = state["messages"][-1]
        if next_tool != "none" and isinstance(last, AIMessage) and not last.tool_calls:
            messages.append(next_step_note(model, next_tool))
            update["next_tool"] = "none"  # used up, so the request can end after this turn

        if results:
            messages.append(pick_note(model, how))  # how to reply with the items
        if results and how == "forced":
            # Forced reply: the model only picks numbers, and the code shows the items.
            # One hand-back per request, so that it cannot go round in circles
            reply, next_tool = await answer_with_cards(model, messages, results, [] if "next_tool" in state else names)
            return {"messages": [reply], "next_tool": next_tool}

        if results:
            # Free mode: the model writes its own reply and cites items like [4].
            # Its text is kept from the stream, so that the items can be filled in first
            model = add_tags(model, "nostream")
        reply = await model.ainvoke(messages)
        if results and not reply.tool_calls:
            reply = AIMessage(refs.render(reply.content))
        return {"messages": [reply], **update}

    # Goes to "tools" if the reply requests a tool. After a picking reply that named a
    # tool still needed, goes back to the model. Otherwise ends
    def after_model(state: AgentState):
        if tools_condition(state) == "tools":
            return "tools"
        return END if state.get("next_tool", "none") == "none" else "model"

    builder = StateGraph(AgentState)
    builder.add_node("model", call_model)
    # The tool node can run every tool, whether the model has loaded it or not
    builder.add_node("tools", ToolNode([*always, *on_request]))
    builder.add_edge(START, "model")
    # Goes to "tools" if the reply requests a tool, otherwise ends
    # The mappings and line breaks are for the LangGraph Visualizer extension
    # The mappings and line breaks are for the LangGraph Visualizer extension
    builder.add_conditional_edges(
        "model",
        after_model,
        {"tools": "tools", "model": "model", END: END},
    )
    builder.add_edge("tools", "model")
    return builder.compile()
