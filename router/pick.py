"""Picks the model for a call: the candidates for the role, run through the checks."""
import logging
from dataclasses import dataclass, field

from router import ledger
from router.checks import budget

CHECKS = [budget.check]  # more checks (quota, health, fit, privacy) go here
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
        # Everything is over its cap: fall back to a free model rather than fail
        free = [m for m in catalog["models"] if m["price_in"] == 0 and m["price_out"] == 0]
        ordered = free[:1]
        notes.append("every model was over its cap" + (f", using {ordered[0]['id']}" if ordered else ""))
        if not ordered:
            raise RuntimeError("; ".join(notes) + ". Raise a cap or add a free model to router/catalog.json.")
    for note in notes:
        log.warning("router: %s (role=%s)", note, role)
    first = ordered[0]
    return Choice(first["id"], first["provider"], first["model"], first["answer_mode"],
                  [m["id"] for m in ordered[1:]], notes)
