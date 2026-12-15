"""Basic web search, with a choice of provider.

Set SEARCH_PROVIDER in .env to "ddg" (default, no key), "tavily" or "brave".
Other tools can call search() to get the results as plain data.
"""
import os
import time
from urllib.parse import urlparse

import httpx
from ddgs import DDGS
from langchain_core.tools import tool

from agent import refs

MAX_RESULTS = 5
MAX_SNIPPET = 300  # characters per result, so a search stays small to read


def _ddg(query: str) -> list[dict]:
    # ddgs asks different engines, and some return broken partial links,
    # so drop those and try again if nothing usable is left
    error = None
    for attempt in range(3):
        if attempt:
            time.sleep(1)  # rapid repeat searches are what make it return nothing
        try:
            region = os.getenv("SEARCH_REGION", "us-en")  # country and language
            results = DDGS().text(query, region=region, max_results=8)
        except Exception as exception:
            error = exception
            continue
        links = [
            {"title": r["title"], "url": r["href"], "snippet": r["body"]}
            for r in results
            # Grokipedia is always put first, even when it does not fit the question
            if r["href"].startswith("http") and "grokipedia.com" not in r["href"]
        ]
        if links:
            return links
    if error:
        raise error
    return []


def _tavily(query: str) -> list[dict]:
    response = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
        json={"query": query, "max_results": MAX_RESULTS},
        timeout=20,
    )
    response.raise_for_status()
    return [
        {"title": r["title"], "url": r["url"], "snippet": r["content"]}
        for r in response.json()["results"]
    ]


def _brave(query: str) -> list[dict]:
    response = httpx.get(
        "https://api.search.brave.com/res/v1/web/search",
        headers={"X-Subscription-Token": os.environ["BRAVE_API_KEY"]},
        params={"q": query, "count": MAX_RESULTS},
        timeout=20,
    )
    response.raise_for_status()
    return [
        {"title": r["title"], "url": r["url"], "snippet": r.get("description", "")}
        for r in response.json().get("web", {}).get("results", [])
    ]


PROVIDERS = {"ddg": _ddg, "tavily": _tavily, "brave": _brave}


def search(query: str, provider: str = "") -> list[dict]:
    """Return up to MAX_RESULTS results, each with a title, url and snippet."""
    provider = provider or os.getenv("SEARCH_PROVIDER") or "ddg"
    if provider not in PROVIDERS:
        raise ValueError(f"unknown search provider {provider}")
    try:
        results = PROVIDERS[provider](query)
        error = None
    except Exception as exception:
        results, error = [], exception
    # still nothing: use Tavily as a backup, if there is a key for it
    if not results and provider != "tavily" and os.getenv("TAVILY_API_KEY"):
        try:
            results, error = _tavily(query), None
        except Exception as exception:
            error = exception
    if error and not results:
        raise error
    results = results[:MAX_RESULTS]
    for result in results:
        result["snippet"] = " ".join(result["snippet"].split())[:MAX_SNIPPET]
    return results


def format_results(results: list[dict]) -> str:
    return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['snippet']}" for r in results)


def numbered_results(results: list[dict]) -> str:
    """Each result gets a number and only its site name. The code keeps the link."""
    parts = []
    for r in results:
        site = urlparse(r["url"]).netloc.removeprefix("www.")
        number = refs.add(short=f"{site} | {r['title']}", full=f"[{r['title']}]({r['url']})", data=r["url"], kind="source")
        parts.append(f"[{number}] {site} | {r['title']}\n{r['snippet']}")
    return "\n\n".join(parts)


@tool
def web_search(query: str) -> str:
    """Search the web. Returns numbered results with the site, title and a short snippet.
    Snippets may be old or incomplete: give a result's number to read_page for details.
    In your answer, cite a result by its number, like [2]."""
    try:
        results = search(query)
    except KeyError as missing:
        return f"Search failed: {missing.args[0]} is not set in .env"
    except Exception as error:
        return f"Search failed: {error}"
    return numbered_results(results) or "No results found. Try different words, or tell the user nothing was found."
