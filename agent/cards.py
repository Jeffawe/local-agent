"""Remembers the cards that tools found, so that code can show or save them by number.

Kept in memory, so it is emptied when the app restarts.
"""
import itertools

_numbers = itertools.count(1)  # never repeats, so two searches cannot clash
_cards: dict[int, str] = {}
_shown = {"heading": "", "numbers": []}  # what the user was shown last


def add(card: str) -> int:
    number = next(_numbers)
    _cards[number] = card
    return number


def remember_shown(heading: str, numbers: list[int]):
    _shown.update(heading=heading, numbers=numbers)


def as_text(numbers: list[int] | None = None) -> str:
    """The cards with these numbers, or else the ones shown last. Empty if there are none."""
    chosen = [n for n in numbers or [] if n in _cards] or _shown["numbers"]
    if not chosen:
        return ""
    listed = "\n".join(f"- {_cards[n]}" for n in chosen)
    return f"{_shown['heading']}\n\n{listed}\n".lstrip()
