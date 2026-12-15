import json
from datetime import date, timedelta
from html import unescape
from typing import Literal
from urllib.parse import urljoin

from lxml import html as lxml_html
from pydantic import BaseModel, Field

from agent.tools.specific.finder import FinderTool


class EventArgs(BaseModel):
    city: str = Field(description="City to look in")
    when: Literal["today", "this weekend", "next week", "this month"] = "this weekend"
    topic: str = Field(default="", description="Optional kind of event, such as comedy or tech")


def date_range(when: str, today: date) -> tuple[date, date]:
    """Turn words into real dates, so that the model never has to."""
    sunday = today + timedelta(days=6 - today.weekday())
    if when == "today":
        return today, today
    if when == "this weekend":  # Friday to Sunday, or what is left of it
        return max(today, sunday - timedelta(days=2)), sunday
    if when == "next week":
        return sunday + timedelta(days=1), sunday + timedelta(days=7)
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
        "Find events and things to do in a city, with dates, venues and links. "
        "Use this instead of web_search for anything about events."
    )
    args_schema = EventArgs
    active = True
    max_pages = 5  # several event sites refuse to be read

    def query(self, args):
        return f"{args.topic} events in {args.city} {args.when}".strip()

    def extract(self, page, url):
        # Event sites describe their events in hidden schema.org blocks
        events = []
        for block in lxml_html.fromstring(page).xpath('//script[@type="application/ld+json"]/text()'):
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
        # Listing pages mix in other cities. Events with no town given are kept
        city = args.city.split(",")[0].strip().lower()
        in_city = not item["town"] or city in item["town"].lower()
        return in_city and item["start"] <= last and item["end"] >= first

    def sort_key(self, item):
        # Things starting in the period come before long-running ones
        return item["already_running"], item["start"]

    def _when(self, item):
        when = f"{item['start']:%a %d %b}"
        if item["end"] != item["start"]:
            when += f" to {item['end']:%a %d %b}"
        return when

    def line(self, item):
        return " | ".join(part for part in (item["name"], self._when(item), item["venue"]) if part)

    def card(self, item):
        details = ", ".join(part for part in (self._when(item), item["venue"]) if part)
        return f"**{item['name']}**: {details} ([details]({item['url']}))"

    def heading(self, args):
        first, last = date_range(args.when, date.today())
        return f"Events in {args.city} from {first:%a %d %b %Y} to {last:%a %d %b %Y}:"
