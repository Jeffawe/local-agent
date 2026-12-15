"""Basic web search, with a choice of provider.

Set SEARCH_PROVIDER in .env to "ddg" (default, no key), "tavily" or "brave".
Other tools can call search() to get the results as plain data.
"""
import os

import httpx
from ddgs import DDGS
from langchain_core.tools import tool

MAX_RESULTS = 5
MAX_SNIPPET = 300  # characters per result, so a search stays small to read


def _ddg(query: str) -> list[dict]:
    # ddgs asks different engines, and some return broken partial links,
    # so drop those and try again if nothing usable is left
    error = None
    for _ in range(3):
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
    results = PROVIDERS[provider](query)[:MAX_RESULTS]
    for result in results:
        result["snippet"] = " ".join(result["snippet"].split())[:MAX_SNIPPET]
    return results


def format_results(results: list[dict]) -> str:
    return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['snippet']}" for r in results)


@tool
def web_search(query: str) -> str:
    """Search the web. Returns titles, links and short snippets.
    Snippets may be old or incomplete: use read_page on a link for details."""
    try:
        results = search(query)
    except KeyError as missing:
        return f"Search failed: {missing.args[0]} is not set in .env"
    except Exception as error:
        return f"Search failed: {error}"
    return format_results(results) or "No results found."
