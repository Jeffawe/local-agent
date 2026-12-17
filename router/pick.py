"""Picks the model for a call: the candidates for the role, run through the checks."""
import logging
import os
from dataclasses import dataclass, field

from router import ledger
from router.checks import budget, fit, health, rate

CHECKS = [fit.check, budget.check, rate.check, health.check]  # more checks (privacy) go here
log = logging.getLogger("router")


@dataclass
class Choice:
    id: str  # catalog id, such as groq/gpt-oss-120b
    provider: str
    model: str
    answer_mode: str
    fallbacks: list[str] = field(default_factory=list)  # catalog ids to try next, in order
    notes: list[str] = field(default_factory=list)  # why models were skipped or put last


def choose(role: str, chars: int = 0) -> Choice:
    """role: the job (main, answer, research ...). chars: how long the request is."""
    catalog = ledger.load_catalog()
    by_id = {m["id"]: m for m in catalog["models"]}
    wanted = catalog["roles"].get(role) or catalog["roles"]["default"]
    # For testing one model: ROUTER_FORCE=groq/gpt-oss-120b in .env puts it first for every role.
    # The checks still apply, so a model over its cap is skipped
    pinned = os.getenv("ROUTER_FORCE", "")
    if pinned:
        if pinned not in by_id:
            raise RuntimeError(f"ROUTER_FORCE={pinned} is not in router/catalog.json")
        wanted = [pinned, *[m for m in wanted if m != pinned]]

    # A paid model that fails should not drop straight to the slow local one: the catalog's
    # "backups" go right after it. A free first choice gets none, so nothing is spent unasked
    first_entry = by_id[wanted[0]]
    if first_entry["price_in"] or first_entry["price_out"]:
        wanted = list(dict.fromkeys([wanted[0], *catalog.get("backups", []), *wanted[1:]]))

    allowed, avoided, notes = [], [], []
    for model_id in wanted:
        entry = by_id[model_id]
        verdict = "allow"
        for check in CHECKS:
            result, why = check(entry, role, chars)
            if result == "deny":
                verdict = "deny"
                notes.append(f"skipped {model_id}: {why}")
                break
            if result == "avoid":
                verdict = "avoid"
                notes.append(f"{model_id} put last: {why}")
        if verdict == "allow":
            allowed.append(entry)
        elif verdict == "avoid":
            avoided.append(entry)

    ordered = allowed + avoided
    if not ordered:
        # Nothing passed: fall back to a free model rather than fail, if the request fits in one
        free = [m for m in catalog["models"] if m["price_in"] == 0 and m["price_out"] == 0
                and fit.check(m, role, chars)[0] == "allow"]
        ordered = free[:1]
        notes.append("no model passed the checks" + (f", using {ordered[0]['id']}" if ordered else ""))
        if not ordered:
            raise RuntimeError("; ".join(notes) + ". Start a new chat if this one is long, raise a cap, or add a free model to router/catalog.json.")
    for note in notes:
        log.warning("router: %s (role=%s)", note, role)
    first = ordered[0]
    return Choice(first["id"], first["provider"], first["model"], first["answer_mode"],
                  [m["id"] for m in ordered[1:]], notes)
