"""The fit check: is there room in this model for the request and its reply?

A model can only hold so many tokens at once ("context" in catalog.json). A chat app sends the
whole chat every time, so a long chat stops fitting. Ollama then drops the oldest part without
saying so, and hosted models refuse the call, so a model that is too small is skipped.
A model with no "context" in the catalog is not checked.
"""
from router.checks.rate import estimate


def check(entry: dict, role: str, chars: int) -> tuple[str, str]:
    """("allow" | "deny", why)"""
    room = entry.get("context")
    need = estimate(entry, role, chars)
    if room and need > room:
        return "deny", f"about {need} tokens do not fit in the {room} it can hold"
    return "allow", ""
