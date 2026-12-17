import operator
import os
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agent.models import add_tags, answer_mode, is_ollama, routes, run_with_fallback
from agent import refs
from agent.picks import answer_with_cards, delegated_items, delegated_note, latest_results, next_step_note, pick_note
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
    "\n- A sub-agent has already checked what it reports: use it, and do not search or read pages for the same "
    "question again. Found items in its report have numbers, like [4]: to show one, write only its number "
    "on its own line, like - [4], and never retype it. Its details and link are filled in for you."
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
def build_graph(tools, mcp_tools=(), menu=None, roles=("main", "answer"), extra_prompt="", keeps_numbers=False):
    # roles: what the model router is asked for on a normal turn and on a turn that picks items
    # extra_prompt: more standing instructions, such as a sub-agent's job
    # keeps_numbers: for a sub-agent, whose reply goes to another agent and not to the user
    use_menu = len(mcp_tools) > MENU_THRESHOLD
    # Shown to the model on every turn
    always = [*tools, make_load_tool(menu)] if use_menu else [*tools, *mcp_tools]
    on_request = list(mcp_tools) if use_menu else []

    # What the model calls send: the same tools and messages, so Ollama's cache is reused
    def prepare(state: AgentState):
        loaded = state.get("loaded", [])
        active = always + [t for t in on_request if t.name in loaded]
        # Tells the model which tools it can use on this turn
        # Added to each request only; it is not saved in the state
        prompt = f"{SYSTEM_PROMPT}\n- {LOAD_TOOL_PROMPT}" if use_menu else SYSTEM_PROMPT
        prompt += extra_prompt
        if any(t.name == "delegate" for t in active):
            prompt += DELEGATE_PROMPT
        return [SystemMessage(prompt), *state["messages"]], active

    # A node: takes the current state, returns what to change in it
    async def call_model(state: AgentState):
        results = latest_results(state["messages"])  # items that a tool has just returned
        delegated = delegated_items(state["messages"])  # items in a sub-agent's report
        # The reply that picks the items is its own role, so the router can give it another model
        role = roles[1] if results else roles[0]
        base, active = prepare(state)
        names = [t.name for t in active]
        # The model router decides which model to use, and which to try if it fails
        candidates = routes(role, base, active)

        async def attempt(candidate):
            bare, profile = candidate.model, candidate.profile
            # The tags are for the call log
            model = bare.bind_tools(active).with_config(tags=[f"role:{role}", f"model:{profile.id}"])
            how = answer_mode(profile)
            messages, update = list(base), {}

            # Straight after the picking reply, say what is left to do
            next_tool = state.get("next_tool", "none")
            last = state["messages"][-1]
            if next_tool != "none" and isinstance(last, AIMessage) and not last.tool_calls:
                messages.append(next_step_note(model, next_tool))
                update["next_tool"] = "none"  # used up, so the request can end after this turn

            # How to reply with the items. After a sub-agent the reply is always free text, because
            # it may have other parts to put together
            if delegated:
                messages.append(delegated_note(model, delegated))
            elif results:
                messages.append(pick_note(model, how))
            if results and how == "forced" and not delegated:
                # Forced reply: the model only picks numbers, and the code shows the items.
                # One hand-back per request, so that it cannot go round in circles
                # Ollama keeps the tools in the request so that its cache is reused. Other providers
                # (Groq, for one) do not allow a forced JSON reply together with tools
                picker = model if is_ollama(model) else add_tags(bare, *model.config.get("tags", []))
                reply, next_tool = await answer_with_cards(picker, messages, results, [] if "next_tool" in state else names, keeps_numbers)
                return {"messages": [reply], "next_tool": next_tool}

            # Once a request has items, a reply may cite them as [4]. Its text is then kept from
            # the stream, so that they can be filled in before the user sees it. A sub-agent's
            # text is never streamed to the user
            holding = refs.has_items()
            if holding or keeps_numbers:
                model = add_tags(model, "nostream")
            reply = await model.ainvoke(messages)
            if holding and not reply.tool_calls:
                reply = AIMessage((refs.label if keeps_numbers else refs.render)(reply.content))
            return {"messages": [reply], **update}

        return await run_with_fallback(candidates, attempt)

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
