"""The ledger: one row for every model call, in SQLite (data/ledger.db).

The cost of a call is worked out when it is recorded, from the catalog prices at that
time, so changing a price later does not change the past. A provider's own figure
(OpenRouter sends the cost it billed) can be passed in and is used instead.
"""
import json
import sqlite3
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_PATH = HERE.parent / "data" / "ledger.db"
DEFAULT_OUTPUT = 300  # tokens, assumed for a role that has no history yet


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute(
        "CREATE TABLE IF NOT EXISTS calls (at REAL, role TEXT, model_id TEXT, provider TEXT, "
        "tokens_in INTEGER, tokens_out INTEGER, seconds REAL, cost REAL, error TEXT)"
    )
    db.execute("CREATE INDEX IF NOT EXISTS calls_at ON calls (at)")
    return db


def load_catalog() -> dict:
    return json.loads((HERE / "catalog.json").read_text())


def load_limits() -> dict:
    return json.loads((HERE / "limits.json").read_text())


def find_model(model_id: str) -> dict | None:
    return next((m for m in load_catalog()["models"] if m["id"] == model_id), None)


def price(entry: dict, tokens_in: int, tokens_out: int) -> float:
    """Dollars, from prices per million tokens."""
    return (tokens_in * entry["price_in"] + tokens_out * entry["price_out"]) / 1_000_000


def record(role: str, model_id: str, tokens_in=None, tokens_out=None, seconds=0.0, cost=None, error="", at=None):
    entry = find_model(model_id)
    provider = entry["provider"] if entry else ""
    if cost is None:
        cost = price(entry, tokens_in or 0, tokens_out or 0) if entry else 0.0
    with _connect() as db:
        db.execute(
            "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (at or time.time(), role, model_id, provider, tokens_in or 0, tokens_out or 0, seconds, cost, error),
        )


def spent(since: float, provider: str = "", model_id: str = "") -> float:
    """Dollars spent since this time (seconds since 1970), for a provider or a model, or all."""
    query, args = "SELECT COALESCE(SUM(cost), 0) FROM calls WHERE at >= ?", [since]
    if provider:
        query, args = query + " AND provider = ?", [*args, provider]
    if model_id:
        query, args = query + " AND model_id = ?", [*args, model_id]
    with _connect() as db:
        return db.execute(query, args).fetchone()[0]


def recent(model_id: str, since: float) -> list[tuple[float, str]]:
    """(time, error) of this model's calls since this time, newest first. error is "" if it worked."""
    with _connect() as db:
        return db.execute(
            "SELECT at, error FROM calls WHERE model_id = ? AND at >= ? ORDER BY at DESC", (model_id, since)
        ).fetchall()


def average_output(role: str, model_id: str) -> int:
    """Tokens a model usually writes for this role, from the last 50 calls, to estimate a call."""
    with _connect() as db:
        row = db.execute(
            "SELECT AVG(tokens_out) FROM (SELECT tokens_out FROM calls WHERE role = ? AND model_id = ? "
            "AND error = '' ORDER BY at DESC LIMIT 50)", (role, model_id)
        ).fetchone()
    return int(row[0]) if row and row[0] else DEFAULT_OUTPUT


def high_output(role: str, model_id: str) -> int:
    """Tokens that 9 in 10 of a model's replies for this role stay under, from the last 50
    calls. For limits, where guessing too low is worse than too high."""
    with _connect() as db:
        sizes = sorted(row[0] for row in db.execute(
            "SELECT tokens_out FROM calls WHERE role = ? AND model_id = ? AND error = '' "
            "ORDER BY at DESC LIMIT 50", (role, model_id)))
    return sizes[int(0.9 * (len(sizes) - 1) + 0.5)] if sizes else DEFAULT_OUTPUT


def used(model_id: str, since: float) -> tuple[int, int]:
    """(requests, tokens in and out) of this model since this time. Failed calls are not counted."""
    with _connect() as db:
        return db.execute(
            "SELECT COUNT(*), COALESCE(SUM(tokens_in + tokens_out), 0) FROM calls "
            "WHERE model_id = ? AND at >= ? AND error = ''", (model_id, since)
        ).fetchone()


def report(since: float) -> list[tuple]:
    """(provider, model_id, role, calls, tokens_in, tokens_out, dollars) since this time."""
    with _connect() as db:
        return db.execute(
            "SELECT provider, model_id, role, COUNT(*), SUM(tokens_in), SUM(tokens_out), SUM(cost) "
            "FROM calls WHERE at >= ? GROUP BY provider, model_id, role ORDER BY SUM(cost) DESC", (since,)
        ).fetchall()
