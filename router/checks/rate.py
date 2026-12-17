"""The rate limit check: would this call go over the provider's own limits?

A provider such as Groq allows so many requests and tokens a minute and a day, and refuses
the call when one is passed. This adds up our calls in the ledger, adds an estimate of this
call, and skips a model that would refuse it.
  the call alone is too big, or the day is used up -> "deny"
  it does not fit in what is left of this minute   -> "avoid" (used only if nothing better is left)
Settings are in limits.json under "rate_limits", for each model: requests_minute, requests_day,
tokens_minute, tokens_day. A limit that is left out is not checked, and neither is a model.
It cannot see calls made outside this app, or ones still running: a refusal is then retried
(agent/models.py).
"""
import time

from router import ledger

MINUTE, DAY = 60, 86400  # the periods are rolling: the last 24 hours, not since midnight
# The 4 characters a token rule came out about 25% low on requests full of tool definitions
MARGIN = 1.3


def estimate(entry: dict, role: str, chars: int) -> int:
    """Tokens for this call, in and out, on the high side."""
    return int(chars / 4 * MARGIN) + ledger.high_output(role, entry["id"])


def check(entry: dict, role: str, chars: int, now: float | None = None) -> tuple[str, str]:
    """("allow" | "avoid" | "deny", why)"""
    limits = ledger.load_limits().get("rate_limits", {}).get(entry["id"])
    if not limits:
        return "allow", ""
    now = now or time.time()
    no_limit = float("inf")
    need = estimate(entry, role, chars)

    per_minute = limits.get("tokens_minute", no_limit)
    if need > per_minute:
        return "deny", f"about {need} tokens, over its limit of {per_minute} a minute"

    for period, seconds, verdict in (("day", DAY, "deny"), ("minute", MINUTE, "avoid")):
        requests, tokens = ledger.used(entry["id"], now - seconds)
        most_requests = limits.get(f"requests_{period}", no_limit)
        most_tokens = limits.get(f"tokens_{period}", no_limit)
        if requests + 1 > most_requests:
            return verdict, f"its {most_requests} requests a {period} are used up"
        if tokens + need > most_tokens:
            return verdict, f"about {need} tokens do not fit: {tokens} of {most_tokens} a {period} are used"
    return "allow", ""
