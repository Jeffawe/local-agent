"""One store for everything the model should refer to by number instead of writing out.

A tool registers a thing with two forms:
    short  what the model reads         "python.org | Download Python"
    full   what the user should see     "[Download Python](https://python.org/downloads)"
    data   what other tools can use     the web address, for read_page
The model then says "3" or "[3]" and the code puts the full form back.
Numbers never repeat, so things from different tools and requests cannot clash.
Kept in memory, so it is emptied when the app restarts.

What belongs to one request (which numbers it made, which pages it opened, what it showed)
is kept apart in a Request, so that requests running at the same time do not mix.
Sub-agents of a request share its Request.
"""
import re
from contextvars import ContextVar
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage

MAX_KEPT = 500  # the oldest are dropped after this many


@dataclass
class Ref:
    short: str
    full: str
    data: str = ""
    kind: str = ""  # "item" for found things such as events, "source" for web pages


@dataclass
class Request:
    made: set[int] = field(default_factory=set)  # the numbers this request registered
    opened: list[int] = field(default_factory=list)  # sources the model read, in order
    heading: str = ""  # the heading of the items found last
    shown_heading: str = ""  # the items the user was shown last, for save_items
    shown: list[int] = field(default_factory=list)
    picked: list[int] = field(default_factory=list)  # every item picked to be shown


_refs: dict[int, Ref] = {}
_last = 0
# What was shown last by any request. A follow-up such as "save those" is a new request,
# so save_items falls back to this when its own request has shown nothing
_last_shown = Request()
_request: ContextVar[Request | None] = ContextVar("request", default=None)


def begin() -> Request:
    """Call when a request starts. Tasks and threads started afterwards share this Request."""
    request = Request()
    _request.set(request)
    return request


def _current() -> Request:
    # Without begin() (a script, a test) one Request lasts for the whole run
    return _request.get() or begin()


def add(short: str, full: str, data: str = "", kind: str = "") -> int:
    global _last
    _last += 1
    _refs[_last] = Ref(short, full, data, kind)
    _current().made.add(_last)
    if len(_refs) > MAX_KEPT:
        del _refs[next(iter(_refs))]  # a dict keeps its order, so this is the oldest
    return _last


def get(number: int) -> Ref | None:
    return _refs.get(number)


def link(reference, opened: bool = False) -> str | None:
    """The web address for a source's number, or for a full link. None if it is neither.

    opened=True notes that the model read it, so that it is listed under Sources."""
    text = str(reference).strip().strip("[]")
    if text.isdigit():
        ref = get(int(text))
        if not (ref and ref.kind == "source"):
            return None
        if opened:
            opened = _current().opened
            opened.append(int(text))
            del opened[:-100]
        return ref.data
    return text if text.startswith(("http://", "https://")) else None


def sources_footer(text: str) -> str:
    """What is added under a reply. "Sources": what it cites as [3], and every page the model
    opened. "Links": the items picked, if the reply lost all their links (a model that
    retyped them)."""
    request = _current()
    footer = ""
    linked = {n: re.findall(r"\((https?://[^)\s]+)\)", _refs[n].full) for n in request.picked if n in _refs}
    linked = {n: urls for n, urls in linked.items() if urls}
    if linked and not any(url in text for urls in linked.values() for url in urls):
        footer += "\n\nLinks:\n" + "\n".join(f"- {_refs[n].full}" for n in linked)

    cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    numbers = dict.fromkeys(
        n for n in [*cited, *request.opened]
        if n in request.made and (ref := _refs.get(n)) and ref.kind == "source"
    )
    if numbers:
        footer += "\n\nSources:\n" + "\n".join(f"[{n}] {_refs[n].full}" for n in numbers)
    return footer


def remember_shown(heading: str, numbers: list[int]):
    request = _current()
    request.shown_heading, request.shown = heading, numbers
    request.picked += [n for n in numbers if n not in request.picked]
    _last_shown.shown_heading, _last_shown.shown = heading, numbers


def as_text() -> str:
    """The full form of the items shown in this request, or else of the ones shown last by
    any request. Empty if there are none."""
    request = _current()
    shown = request if request.shown else _last_shown
    listed = "\n".join(f"- {_refs[n].full}" for n in shown.shown if n in _refs)
    if not listed:
        return ""
    return f"{shown.shown_heading}\n\n{listed}\n".lstrip()


def set_heading(heading: str):
    _current().heading = heading


def has_items() -> bool:
    """Whether this request has found items, so that a reply may cite them."""
    return any((ref := _refs.get(n)) and ref.kind == "item" for n in _current().made)


def _cited_items(text: str, show) -> tuple[str, list[int]]:
    """Replaces each cited item, like [4] or [4, 7], with show(number, ref). Each item appears
    once. Sources stay as they are and unknown numbers are left alone."""
    seen = []

    def expand(match):
        parts = []
        for number in (int(n) for n in re.findall(r"\d+", match.group(1))):
            ref = _refs.get(number)
            if ref and ref.kind == "item":
                if number not in seen:
                    seen.append(number)
                    parts.append(show(number, ref))
            else:
                parts.append(f"[{number}]")
        return " ".join(parts)

    out = re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", expand, text)
    if seen:
        out = re.sub(r"^[ \t]*[-*][ \t]*\n", "", out, flags=re.M)  # a bullet left empty by a repeat
    return out, seen


def cited(text: str) -> list[int]:
    """The numbers of the items a text cites, each once."""
    return _cited_items(text, lambda number, ref: "")[1]


def render(text: str) -> str:
    """For the user: cited items are filled in with their full form."""
    heading = _current().heading
    out, seen = _cited_items(text, lambda number, ref: ref.full)
    # A model may retype the item after its number: the full form already has it
    for number in seen:
        short = _refs[number].short
        for retyped in (short, short.split(" | ")[0].strip()):
            out = re.sub(rf"(?m)^(.*\)) +{re.escape(retyped)}[ \t]*$", r"\1", out)
    if seen:
        remember_shown(heading, seen)  # for save_items
        out = f"{heading}\n\n{out}" if heading and heading not in out else out
    return out


def label(text: str) -> str:
    """For the agent above a sub-agent: cited items keep their number, with the short form,
    so that it can show one by writing the number."""
    out, seen = _cited_items(text, lambda number, ref: f"[{number}] {ref.short}")
    if seen:
        remember_shown(_current().heading, seen)
    return out


def reply_text(messages) -> str:
    """Everything the assistant said since the user last spoke."""
    said = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and message.content:
            said.insert(0, message.content)
    return "\n\n".join(said)
