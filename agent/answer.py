"""The last reply after a tool returned cards: the model picks, the code displays."""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import cards as shelf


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
    forced = model.bind(format=pick_schema(list(cards), tool_names)).with_config(tags=["nostream"])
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
    shelf.remember_shown(heading, picks)  # for save_items
    listed = "\n".join(f"- {cards[number]}" for number in picks)
    text = "\n\n".join(part for part in (heading, listed, comment) if part)
    return AIMessage(text), next_tool


def next_step_note(tool_name: str) -> ToolMessage:
    """Sent with one request only. Without it the model may think it has finished."""
    # Not a HumanMessage: the model's template adds "/no_think" to the last user message
    # only, so a new one changes the earlier text and Ollama has to read it all again
    note = f"The items above have been shown to the user. Now call {tool_name} to finish the request. Do not retype the items."
    return ToolMessage(note, tool_call_id="next-step")


def reply_text(messages) -> str:
    """Everything the assistant said since the user last spoke."""
    said = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.content:
            said.insert(0, message.content)
    return "\n\n".join(said)
