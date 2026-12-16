"""The cost check: would this call push a provider or a model over its spending limit?

It adds up what the ledger says was spent today and this month, adds an estimate of
this call, and compares the total with the caps in limits.json.
  over a cap          -> "deny"
  over the soft share -> "avoid" (used only if nothing better is left)
"""
import time
from datetime import datetime

from router import ledger


def _starts(now: float) -> dict[str, float]:
    today = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    return {"day": today.timestamp(), "month": today.replace(day=1).timestamp()}


def estimate(entry: dict, role: str, chars: int) -> float:
    """Dollars for this call. Input is about 4 characters a token; output is what this
    role has usually written with this model."""
    return ledger.price(entry, chars // 4, ledger.average_output(role, entry["id"]))


def check(entry: dict, role: str, chars: int, now: float | None = None) -> tuple[str, str]:
    """("allow" | "avoid" | "deny", why)"""
    limits = ledger.load_limits()
    soft = limits.get("soft", 0.8)
    now = now or time.time()
    cost = estimate(entry, role, chars)
    caps = [
        ("provider " + entry["provider"], limits["providers"].get(entry["provider"], {}), {"provider": entry["provider"]}),
        ("model " + entry["id"], limits["models"].get(entry["id"], {}), {"model_id": entry["id"]}),
    ]
    verdict, why = "allow", ""
    for label, cap, who in caps:
        for period, start in _starts(now).items():
            cap_usd = cap.get(f"{period}_usd")
            if cap_usd is None:
                continue
            total = ledger.spent(start, **who) + cost
            if total > cap_usd:
                return "deny", f"{label} would pass its {period} cap (${total:.4f} of ${cap_usd})"
            if total > soft * cap_usd and verdict == "allow":
                verdict, why = "avoid", f"{label} is past {soft:.0%} of its {period} cap (${total:.4f} of ${cap_usd})"
    return verdict, why
