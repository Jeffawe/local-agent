import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from langchain_core.tools import tool

from agent import refs

MAX_CHARS = 6000  # keeps a long page from flooding the model
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
# Some sites, such as Wikipedia, reject clients that do not name themselves
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; local-agent/0.1)"}


def _is_public(url: str) -> bool:
    """True only for web addresses outside this machine and local network."""
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    addresses = socket.getaddrinfo(parts.hostname, None)
    return all(ipaddress.ip_address(a[4][0]).is_global for a in addresses)


def download(url: str) -> bytes:
    # Redirects are followed by hand so that every hop gets checked
    for _ in range(MAX_REDIRECTS):
        if not _is_public(url):
            raise ValueError("only public http(s) addresses are allowed")
        with httpx.stream("GET", url, headers=HEADERS, timeout=10) as response:
            if response.has_redirect_location:
                url = urljoin(url, response.headers["location"])
                continue
            response.raise_for_status()
            body = b""
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > MAX_BYTES:
                    break
            return body
    raise ValueError("too many redirects")


@tool
def read_page(page: str) -> str:
    """Read the main text of a web page.

    Args:
        page: The number of a search result, or a full link that starts with http
    """
    url = refs.link(page, opened=True)
    if not url:
        return "Give the number of a search result, or a full link that starts with http."
    try:
        text = trafilatura.extract(download(url))
    except Exception as error:
        return f"Could not read the page: {error}"

    return text[:MAX_CHARS] if text else "No readable text found on that page."
