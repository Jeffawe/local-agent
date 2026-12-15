"""Two ways to write a file, so that each has one obvious job."""
from pathlib import Path

from langchain_core.tools import tool

from agent import cards

# The same folder the file reading tools use
WORKSPACE = Path(__file__).resolve().parents[3] / "workspace"


def _write(filename: str, content: str) -> str:
    name = Path(filename).name  # drops any folders, so nothing lands outside the workspace
    if name in ("", ".."):
        return "Give a file name such as notes.txt."
    WORKSPACE.mkdir(exist_ok=True)
    (WORKSPACE / name).write_text(content.rstrip() + "\n")
    return f"Saved to {name}."


@tool
def save_items(filename: str, numbers: list[int] | None = None) -> str:
    """Save found items, such as events, to a file. The items are written for you.

    Args:
        filename: A name such as events.txt
        numbers: Leave out to save the items just shown. Otherwise the item numbers to save.
    """
    text = cards.as_text(numbers)
    if not text:
        return "There are no items to save. Find some first."
    return _write(filename, text)


@tool
def save_file(filename: str, text: str) -> str:
    """Write your own text, such as a note, to a file. For found items use save_items instead.

    Args:
        filename: A name such as notes.txt
        text: The text to write
    """
    return _write(filename, text)
