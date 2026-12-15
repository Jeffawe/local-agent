import json
from datetime import date, timedelta
from html import unescape
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin

from lxml import html as lxml_html
from pydantic import BaseModel, Field

from agent import refs
from agent.tools.specific.finder import FinderTool, site

# Event sites you trust, per city. Edit this file to add more.
# {when} becomes this-weekend, next-week and so on, for sites that have such pages
SOURCES_FILE = Path(__file__).resolve().parents[3] / "event_sources.json"
MAX_FOUND_SOURCES = 4  # of the model's search results


class EventArgs(BaseModel):
    city: str = Field(description="City to look in")
    when: Literal["today", "this weekend", "next week", "this month"] = "this weekend"
    sources: list[int] = Field(
        default_factory=list,
        description="Numbers of extra event sites from a web_search. Leave empty to use the usual sites.",
    )


class ReadEventsArgs(BaseModel):
    page: str = Field(description="The number of a search result, or a full link")
    when: Literal["today", "this weekend", "next week", "this month", "upcoming"] = "upcoming"


def static_links(city: str, when: str) -> list[str]:
    """The sites in event_sources.json for this city, with the time period filled in."""
    try:
        known = json.loads(SOURCES_FILE.read_text())
    except (OSError, ValueError):
        return []
    name = city.split(",")[0].strip().lower().removesuffix(" city")
    return [url.replace("{when}", when.replace(" ", "-")) for url in known.get(name, [])]


def date_range(when: str, today: date) -> tuple[date, date]:
    """Turn words into real dates, so that the model never has to."""
    sunday = today + timedelta(days=6 - today.weekday())
    if when == "today":
        return today, today
    if when == "this weekend":  # Friday to Sunday, or what is left of it
        return max(today, sunday - timedelta(days=2)), sunday
    if when == "next week":
        return sunday + timedelta(days=1), sunday + timedelta(days=7)
    if when == "upcoming":
        return today, today + timedelta(days=90)
    next_month = (today.replace(day=28) + timedelta(days=4)).replace(day=1)
    return today, next_month - timedelta(days=1)


def _walk(node):
    """Yield every object in the data, however deeply it is nested."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _day(value) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


class EventTool(FinderTool):
    name = "find_events"
    description = (
        "Find events and things to do in a city, with dates and venues. It reads the usual event sites "
        "for the city. To check more places, first use web_search to find event listing sites, then give "
        "the numbers of the good ones in sources. Use this instead of web_search for anything about events."
    )
    args_schema = EventArgs
    active = True
    max_items = 20
    no_links_hint = (
        "Use web_search to find event listing sites for the city, then call this again with their numbers in sources."
    )

    def links(self, args):
        found = [url for number in args.sources[:MAX_FOUND_SOURCES] if (url := refs.link(number))]
        return list(dict.fromkeys([*static_links(args.city, args.when), *found]))

    def extract(self, page, url):
        # Event sites describe their events in hidden schema.org blocks
        events = []
        try:
            document = lxml_html.fromstring(page.decode("utf-8"))  # without this, accents come out garbled
        except (UnicodeDecodeError, ValueError):
            document = lxml_html.fromstring(page)
        for block in document.xpath('//script[@type="application/ld+json"]/text()'):
            try:
                data = json.loads(block)
            except ValueError:
                continue
            for item in _walk(data):
                start = _day(item.get("startDate"))
                if not (start and item.get("name") and "Event" in str(item.get("@type"))):
                    continue
                place = item.get("location")
                place = place[0] if isinstance(place, list) and place else place
                address = place.get("address") if isinstance(place, dict) else None
                town = address.get("addressLocality") if isinstance(address, dict) else ""
                link = item.get("url")
                events.append({
                    "name": unescape(str(item["name"])).strip(),
                    "start": start,
                    "end": _day(item.get("endDate")) or start,
                    "venue": unescape(str(place.get("name") or "")) if isinstance(place, dict) else "",
                    "url": urljoin(url, link).split("?")[0] if isinstance(link, str) else url,
                    "town": str(town or ""),
                })
        return events

    def keep(self, item, args):
        first, last = date_range(args.when, date.today())
        item["already_running"] = item["start"] < first
        return item["start"] <= last and item["end"] >= first

    def sort_key(self, item):
        # Things starting in the period come before long-running ones
        return item["already_running"], item["start"]

    def _when(self, item):
        when = f"{item['start']:%a %d %b}"
        if item["end"] != item["start"]:
            when += f" to {item['end']:%a %d %b}"
        return when

    def line(self, item):
        parts = (item["name"], self._when(item), item["venue"], item["town"])
        return " | ".join(part for part in parts if part)

    def card(self, item):
        details = ", ".join(part for part in (self._when(item), item["venue"]) if part)
        return f"**{item['name']}**: {details} ([details]({item['url']}))"

    def heading(self, args):
        first, last = date_range(args.when, date.today())
        return f"Events in {args.city} from {first:%a %d %b %Y} to {last:%a %d %b %Y}:"


class ReadEventsTool(EventTool):
    """The same tool, pointed at one page."""

    name = "read_events"
    description = (
        "List the events on one web page: a link the user gave, or the number of a web_search result."
    )
    args_schema = ReadEventsArgs
    no_links_hint = "Give the number of a search result, or a full link that starts with http."

    def links(self, args):
        url = refs.link(args.page)
        return [url] if url else []

    def heading(self, args):
        first, last = date_range(args.when, date.today())
        return f"Events on {site(refs.link(args.page))} from {first:%a %d %b %Y} to {last:%a %d %b %Y}:"
