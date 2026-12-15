"""One store for everything the model should refer to by number instead of writing out.

A tool registers a thing with two forms:
    short  what the model reads         "python.org | Download Python"
    full   what the user should see     "[Download Python](https://python.org/downloads)"
    data   what other tools can use     the web address, for read_page
The model then says "3" or "[3]" and the code puts the full form back.
Numbers never repeat, so things from different tools cannot clash.
Kept in memory, so it is emptied when the app restarts.
"""
import re
from dataclasses import dataclass

MAX_KEPT = 500  # the oldest are dropped after this many


@dataclass
class Ref:
    short: str
    full: str
    data: str = ""
    kind: str = ""  # "item" for found things such as events, "source" for web pages


_refs: dict[int, Ref] = {}
_last = 0
_opened: list[int] = []  # sources the model read, in order
_shown = {"heading": "", "numbers": []}  # the items the user was shown last


def add(short: str, full: str, data: str = "", kind: str = "") -> int:
    global _last
    _last += 1
    _refs[_last] = Ref(short, full, data, kind)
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
            _opened.append(int(text))
            del _opened[:-100]
        return ref.data
    return text if text.startswith(("http://", "https://")) else None


def mark() -> int:
    """Call when a request starts. Only numbers made after this belong to the request."""
    return _last


def sources_footer(text: str, since: int) -> str:
    """The Sources list for a reply: what it cites as [3], and every page the model opened."""
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    numbers = dict.fromkeys(
        n for n in [*cited, *_opened]
        if n > since and (ref := _refs.get(n)) and ref.kind == "source"
    )
    if not numbers:
        return ""
    return "\n\nSources:\n" + "\n".join(f"[{n}] {_refs[n].full}" for n in numbers)


def remember_shown(heading: str, numbers: list[int]):
    _shown.update(heading=heading, numbers=numbers)


def as_text(numbers: list[int] | None = None) -> str:
    """The full form of these items, or else of the ones shown last. Empty if there are none."""
    chosen = [n for n in numbers or [] if (ref := get(n)) and ref.kind == "item"] or _shown["numbers"]
    if not chosen:
        return ""
    listed = "\n".join(f"- {_refs[n].full}" for n in chosen if n in _refs)
    return f"{_shown['heading']}\n\n{listed}\n".lstrip()
