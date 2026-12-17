"""After a tool returns items: the model only picks their numbers (forced JSON), or cites them, and the code shows them."""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import refs
from agent.models import add_tags, force_json, note


# Added to the request when a tool has returned items, to tell the model how to reply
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
# After a sub-agent reported items. The reply may have other parts too, so only the items are restricted
DELEGATED_INSTRUCTION = (
    "Sub-agents found these items: {numbers}. To show one, write only its number in square brackets on its "
    "own line, like \"- [{first}]\". Do not put them in a table, and never write an item's name, date or place: "
    "they are filled in for you. This is only for those numbers. Everything else is not filled in, so write "
    "the other parts of the reply out in full, in your own words. "
    "If a part of the request is not done yet, call the tool for it first."
)


def delegated_note(model, numbers: list[int]):
    listed = ", ".join(map(str, numbers))
    return note(model, DELEGATED_INSTRUCTION.format(numbers=listed, first=numbers[0]))


def pick_note(model, answer_mode: str):
    return note(model, FREE_INSTRUCTION if answer_mode == "free" else FORCED_INSTRUCTION)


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


def delegated_items(messages) -> list[int]:
    """The numbers of the items sub-agents have reported since the user last spoke. Not only
    just now: a model may delegate the parts one after the other, and reply after the last."""
    numbers = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, ToolMessage) and isinstance(message.artifact, dict):
            numbers = [*message.artifact.get("items", []), *numbers]
    return list(dict.fromkeys(numbers))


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


async def answer_with_cards(model, messages, results, tool_names, as_numbers=False) -> tuple[AIMessage, str]:
    """Returns the finished reply, and the tool still needed ("none" if done)."""
    cards = {number: card for result in results for number, card in result["cards"].items()}
    # "nostream" keeps the raw JSON out of the streamed reply
    forced = add_tags(force_json(model, pick_schema(list(cards), tool_names)), "nostream")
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
    if as_numbers:  # for the agent above a sub-agent, which shows them itself
        listed = "\n".join(f"- [{number}] {refs.get(number).short}" for number in picks)
    else:
        listed = "\n".join(f"- {cards[number]}" for number in picks)
    text = "\n\n".join(part for part in (heading, listed, comment) if part)
    return AIMessage(text), next_tool


def next_step_note(model, tool_name: str):
    """Sent with one request only. Without it the model may think it has finished."""
    return note(model, f"The items above have been shown to the user. Now call {tool_name} to finish the request. Do not retype the items.")
