"""Base class for tools that find one kind of thing on the web.

The steps are the same every time, and run in code, not in the model:
    get the links -> read the pages -> pull out items -> filter -> numbered list
The model sees the numbered short list and only picks numbers. The full cards,
with their links, are kept by the code and shown by the graph's "answer" step.
A new tool only says what differs: which links to read, and what an item is.
"""
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

from pydantic import BaseModel

from agent import refs
from agent.picks import instruction
from agent.tools.general.page import download
from agent.tools.specific.base import SpecificTool

def site(url: str) -> str:
    return urlparse(url).netloc.removeprefix("www.")


class FinderTool(SpecificTool):
    response_format = "content_and_artifact"
    # Limits, so that the result stays small
    max_items = 10
    # Told to the model when there is nothing to read
    no_links_hint = ""

    # --- each tool writes these ---

    @abstractmethod
    def links(self, args: BaseModel) -> list[str]:
        """The pages to read."""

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

    def _items_from(self, url: str) -> list[dict] | None:
        try:
            return self.extract(download(url), url)
        except Exception:
            return None  # one bad page should not stop the others

    def run(self, **kwargs) -> tuple[str, dict | None]:
        args = self.args_schema(**kwargs)
        try:
            links = self.links(args)
        except Exception as error:
            return f"Could not get the pages to read: {error}", None
        if not links:
            return f"There are no pages to read. {self.no_links_hint}".strip(), None

        with ThreadPoolExecutor() as pool:  # reads the pages at the same time
            pages = list(pool.map(self._items_from, links))
        # So that the model can tell which sites worked
        sites = ", ".join(
            f"{site(link)} ({'could not be read' if page is None else f'{len(page)} found'})"
            for link, page in zip(links, pages)
        )

        # Each page's items in order. Taking turns between pages keeps one big
        # site from using up every place, so each site is heard
        found = {}  # keyed by the line itself, which removes duplicates
        per_page = []
        for items in pages:
            kept = [item for item in items or [] if self.keep(item, args)]
            own = []
            for item in sorted(kept, key=self.sort_key):
                line = self.line(item)
                if line not in found:
                    found[line] = item
                    own.append(line)
            per_page.append(own)
        if not found:
            return f"Nothing found. Pages checked: {sites}", None

        lines = []
        for turn in range(max(map(len, per_page))):
            lines += [own[turn] for own in per_page if turn < len(own)]
        lines = sorted(lines[: self.max_items], key=lambda line: self.sort_key(found[line]))

        heading = self.heading(args)
        full, numbered = {}, []
        for line in lines:
            card = self.card(found[line])
            number = refs.add(short=line, full=card, kind="item")
            numbered.append(f"[{number}] {line}")
            full[number] = card
        refs.set_heading(heading)
        content = "\n".join([heading, f"Pages read: {sites}", *numbered, "", instruction()])
        return content, {"heading": heading, "cards": full}
