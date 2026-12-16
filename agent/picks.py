"""After a tool returns items: the model only picks their numbers (forced JSON), or cites them, and the code shows them."""
import json
import os

from langchain_core.messages import AIMessage, ToolMessage

from agent import refs
from agent.models import force_json


def mode() -> str:
    """"forced": after a tool returns items, the model fills in a forced JSON reply (picks and next).
    "free": the model writes its own reply and cites items like [4]; the code fills them in."""
    return "free" if os.getenv("ANSWER_MODE", "forced").lower() == "free" else "forced"


# Added to what a tool returns, to tell the model how to reply
FORCED_INSTRUCTION = (
    "Pick the numbers of the items worth showing and add a one sentence comment. "
    "The items are shown to the user for you. In \"next\", use \"none\" unless the user also asked for "
    "something else, such as saving or scheduling, and then name the tool for it. Do not offer more details."
)
FREE_INSTRUCTION = (
    "Show the items worth showing, one per line, with only the number in square brackets and nothing after it, "
    "like \"- [4]\". Never write an item's name or details: they are filled in for you. "
    "Then add a one sentence comment. If the user also asked for something else, such as saving or "
    "scheduling, call that tool instead. Do not offer more details."
)


def instruction() -> str:
    return FREE_INSTRUCTION if mode() == "free" else FORCED_INSTRUCTION


def latest_results(messages) -> list[dict]:
    """The cards returned by the tools that just ran, if any."""
    results = []
    for message in reversed(messages):
        if not isinstance(message, ToolMessage):
            break
        # Other tools may set an artifact too, so look for "cards"
        if isinstance(message.artifact, dict) and message.artifact.get("cards"):
            results.insert(0, message.artifact)
    return results


def pick_schema(numbers: list[int], tool_names: list[str]) -> dict:
    """Ollama only lets the model write text that fits this."""
    return {
        "type": "object",
        "properties": {
            "picks": {
                "type": "array",
                "items": {"type": "integer", "enum": numbers},
                "minItems": 1,
                "maxItems": len(numbers),
            },
            "comment": {"type": "string"},
            # What is still left to do after showing the items
            "next": {"type": "string", "enum": [*tool_names, "none"]},
        },
        "required": ["picks", "comment", "next"],
    }


async def answer_with_cards(model, messages, results, tool_names) -> tuple[AIMessage, str]:
    """Returns the finished reply, and the tool still needed ("none" if done)."""
    cards = {number: card for result in results for number, card in result["cards"].items()}
    # "nostream" keeps the raw JSON out of the streamed reply
    forced = force_json(model, pick_schema(list(cards), tool_names)).with_config(tags=["nostream"])
    reply = await forced.ainvoke(messages)

    try:
        data = json.loads(reply.content)
        picks = list(dict.fromkeys(n for n in data["picks"] if n in cards))  # no repeats
        comment = str(data["comment"]).strip()
        next_tool = data["next"] if data["next"] in tool_names else "none"
    except (ValueError, KeyError, TypeError):
        picks, comment, next_tool = [], "", "none"  # for example, a reply that was cut off

    picks = picks or list(cards)  # never answer with nothing
    heading = "\n".join(result["heading"] for result in results)
    refs.remember_shown(heading, picks)  # for save_items
    listed = "\n".join(f"- {cards[number]}" for number in picks)
    text = "\n\n".join(part for part in (heading, listed, comment) if part)
    return AIMessage(text), next_tool


def next_step_note(tool_name: str) -> ToolMessage:
    """Sent with one request only. Without it the model may think it has finished."""
    # Not a HumanMessage: the model's template adds "/no_think" to the last user message
    # only, so a new one changes the earlier text and Ollama has to read it all again
    note = f"The items above have been shown to the user. Now call {tool_name} to finish the request. Do not retype the items."
    return ToolMessage(note, tool_call_id="next-step")
