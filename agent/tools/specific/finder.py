"""Base class for tools that find one kind of thing on the web.

The steps are the same every time, and run in code, not in the model:
    search -> read the top pages -> pull out items -> filter -> short list
The model sees a numbered short list and only picks numbers. The full cards,
with their links, are kept by the code and shown by the graph's "answer" step.
A new tool only says what differs: what to search, and what an item is.
"""
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from agent import cards
from agent.tools.general.page import download
from agent.tools.general.search import search
from agent.tools.specific.base import SpecificTool

# Tells the model how to fill in the forced reply (see agent/answer.py)
INSTRUCTION = (
    "Pick the numbers of the items worth showing and add a one sentence comment. "
    "The items are shown to the user for you. In \"next\", name the tool you still have to call "
    "to finish the user's request, or \"none\" if showing the items finishes it."
)


class FinderTool(SpecificTool):
    response_format = "content_and_artifact"
    # Limits, so that the result stays small
    max_pages = 4
    max_items = 10

    # --- each tool writes these ---

    @abstractmethod
    def query(self, args: BaseModel) -> str:
        """What to search the web for."""

    @abstractmethod
    def extract(self, page: bytes, url: str) -> list[dict]:
        """Pull the items out of one page."""

    @abstractmethod
    def line(self, item: dict) -> str:
        """One item as one short line. The model reads this, so leave out links."""

    @abstractmethod
    def card(self, item: dict) -> str:
        """One item in full, as the user will see it (markdown)."""

    # --- each tool may change these ---

    def heading(self, args: BaseModel) -> str:
        return "Found:"

    def keep(self, item: dict, args: BaseModel) -> bool:
        return True

    def sort_key(self, item: dict):
        return 0  # keeps the order in which items were found

    # --- shared by every tool ---

    def _items_from(self, url: str) -> list[dict]:
        try:
            return self.extract(download(url), url)
        except Exception:
            return []  # one bad page should not stop the others

    def run(self, **kwargs) -> tuple[str, dict | None]:
        args = self.args_schema(**kwargs)
        try:
            links = [result["url"] for result in search(self.query(args))]
        except Exception as error:
            return f"Search failed: {error}", None
        links = links[: self.max_pages]

        with ThreadPoolExecutor() as pool:  # reads the pages at the same time
            pages = list(pool.map(self._items_from, links))

        found = {}  # keyed by the line itself, which removes duplicates
        for items in pages:
            for item in items:
                if self.keep(item, args):
                    found.setdefault(self.line(item), item)

        lines = sorted(found, key=lambda line: self.sort_key(found[line]))
        if not lines:
            return "Nothing found. Pages checked:\n" + "\n".join(links), None

        heading = self.heading(args)
        full, numbered = {}, []
        for line in lines[: self.max_items]:
            card = self.card(found[line])
            number = cards.add(card)
            numbered.append(f"[{number}] {line}")
            full[number] = card
        content = "\n".join([heading, *numbered, "", INSTRUCTION])
        return content, {"heading": heading, "cards": full}
