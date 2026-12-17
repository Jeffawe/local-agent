"""The health check: is this model failing right now?

It looks at the model's latest calls in the ledger. If the most recent ones all failed
(errors in a row, with no success since), the model is put last for a short rest, so that
calls do not keep going to a model that is down, rate limited or has a bad key. After the
rest, the next call tries it again, and one success clears it.
Settings are in limits.json under "health":
  errors       how many failures in a row start a rest (default 2)
  window_s     only calls this recent are looked at (default 300)
  cooldown_s   how long the rest lasts, from the latest failure (default 120)
"""
import time

from router import ledger


def check(entry: dict, role: str, chars: int, now: float | None = None) -> tuple[str, str]:
    """("allow" | "avoid", why)"""
    settings = ledger.load_limits().get("health", {})
    needed, window, cooldown = settings.get("errors", 2), settings.get("window_s", 300), settings.get("cooldown_s", 120)
    now = now or time.time()

    failures = []
    for at, error in ledger.recent(entry["id"], now - window):  # newest first
        if not error:
            break  # a success ends the run of failures
        failures.append(at)
    if len(failures) < needed:
        return "allow", ""
    ago = now - failures[0]
    if ago < cooldown:
        return "avoid", f"{entry['id']} failed {len(failures)} times in a row, last {ago:.0f}s ago (resting {cooldown}s)"
    return "allow", ""  # the rest is over: this call is the test
