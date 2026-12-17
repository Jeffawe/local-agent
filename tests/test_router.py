"""The router: cost and health checks over a temporary ledger and catalog."""
import os
import time

import common
from router import ledger, pick
from router.checks import budget, health

CATALOG = {"models": [
    {"id": "local/q", "provider": "ollama", "model": "q", "price_in": 0, "price_out": 0, "answer_mode": "forced"},
    {"id": "groq/big", "provider": "groq", "model": "big", "price_in": 1.0, "price_out": 2.0, "answer_mode": "free"},
    {"id": "groq/small", "provider": "groq", "model": "small", "price_in": 0.1, "price_out": 0.2, "answer_mode": "free"}],
    "roles": {"default": ["local/q"], "research": ["groq/big", "local/q"], "only": ["groq/big"]}}
LIMITS = {"soft": 0.8, "providers": {"groq": {"day_usd": 0.01, "month_usd": 1.0}}, "models": {}}
ledger.load_catalog = lambda: CATALOG
ledger.load_limits = lambda: LIMITS
big = CATALOG["models"][1]


def fresh():
    ledger.DB_PATH = common.TEMP / f"ledger{time.time_ns()}.db"


fresh()
assert abs(ledger.price(big, 1_000_000, 1_000_000) - 3.0) < 1e-9
choice = pick.choose("main", 4000)
assert (choice.id, choice.provider, choice.answer_mode, choice.fallbacks) == ("local/q", "ollama", "forced", [])
assert abs(budget.estimate(big, "research", 4000) - (1000 * 1 + 300 * 2) / 1e6) < 1e-12
ledger.record("research", "groq/big", 500, 100, cost=0.0)
assert ledger.average_output("research", "groq/big") == 100
print("prices, estimates and the default role: ok")

assert pick.choose("research", 4000).id == "groq/big"
ledger.record("research", "groq/big", 4000, 1500)  # $0.007 of the $0.01 day cap
choice = pick.choose("research", 4000)
assert choice.id == "local/q" and choice.fallbacks == ["groq/big"], choice
ledger.record("research", "groq/big", 1000, 1000)  # over it
choice = pick.choose("research", 4000)
assert choice.id == "local/q" and choice.fallbacks == [], choice
assert budget.check(CATALOG["models"][2], "research", 4000)[0] != "allow"  # a provider cap covers all its models
print("near the cap a paid model goes last, over it it is skipped: ok")

assert pick.choose("only", 4000).id == "local/q"  # everything over its cap: the free model
CATALOG["models"][0]["price_in"] = 1
try:
    pick.choose("only", 4000)
    raise SystemExit("should have failed")
except RuntimeError as error:
    assert "raise a cap" in str(error)
CATALOG["models"][0]["price_in"] = 0
print("with everything over its cap: a free model, or a clear error: ok")

fresh()
ledger.record("research", "groq/big", cost=0.5, at=time.time() - 86400 * 1.5)
starts = budget._starts(time.time())
assert ledger.spent(starts["day"], provider="groq") == 0
assert ledger.spent(starts["month"] - 86400 * 40, provider="groq") == 0.5
assert ledger.report(0)[0][:2] == ("groq", "groq/big")
print("day and month periods, and the report: ok")

fresh()
os.environ["ROUTER_FORCE"] = "groq/small"
assert pick.choose("main", 100).id == "groq/small"
ledger.record("main", "groq/small", cost=0.02)
assert pick.choose("main", 100).id == "local/q"  # caps still apply
os.environ["ROUTER_FORCE"] = "nope"
try:
    pick.choose("main", 1)
    raise SystemExit("should have failed")
except RuntimeError as error:
    assert "not in router/catalog.json" in str(error)
os.environ["ROUTER_FORCE"] = ""
print("ROUTER_FORCE pins a model, obeys caps, rejects unknown ids: ok")

LIMITS.update(providers={}, health={"errors": 2, "window_s": 300, "cooldown_s": 120})
now = time.time()
fail = lambda ago: ledger.record("main", "groq/big", error="429", at=now - ago)
verdict = lambda: health.check(big, "main", 0, now)[0]

fresh()
assert verdict() == "allow"
fail(30)
assert verdict() == "allow"  # one failure is not enough
fail(20)
assert verdict() == "avoid"
ledger.record("main", "groq/big", 10, 10, at=now - 5)
assert verdict() == "allow"  # a success clears it
fresh()
fail(200), fail(190)
assert verdict() == "allow"  # the rest is over
fresh()
fail(400), fail(399)
assert verdict() == "allow"  # too old to count
fresh()
fail(10), fail(5)
choice = pick.choose("research", 400)
assert choice.id == "local/q" and choice.fallbacks == ["groq/big"], choice
assert pick.choose("only", 400).id == "groq/big"  # still used if it is all there is
print("a failing model rests, then is tried again: ok")

# a paid first choice gets the catalog's backups before anything free; a free one gets none
fresh()
CATALOG["backups"] = ["groq/small"]
choice = pick.choose("research", 100)
assert [choice.id, *choice.fallbacks] == ["groq/big", "groq/small", "local/q"], choice
choice = pick.choose("main", 100)
assert [choice.id, *choice.fallbacks] == ["local/q"], choice
del CATALOG["backups"]
print("backups follow a paid model, and are never added to a free one: ok")

# ---- the provider's own limits on requests and tokens
from router.checks import rate

LIMITS.update(health={}, rate_limits={"groq/big": {
    "requests_minute": 3, "requests_day": 5, "tokens_minute": 8000, "tokens_day": 20000}})
verdict = lambda chars=4000: rate.check(big, "research", chars, now)[0]
use = lambda tokens_in, ago, **more: ledger.record("research", "groq/big", tokens_in, 100, at=now - ago, **more)

fresh()
assert rate.estimate(big, "research", 4000) == 1300 + 300  # no history: the default reply
assert verdict() == "allow" and verdict(40000) == "deny"  # alone bigger than a minute allows
use(7000, 30)
assert verdict() == "avoid"
choice = pick.choose("research", 4000)
assert choice.id == "local/q" and choice.fallbacks == ["groq/big"], choice
fresh()
use(7000, 61)
assert verdict() == "allow"  # the minute has passed
fresh()
for ago in (10, 20, 30):
    use(10, ago)
assert verdict() == "avoid"  # requests in a minute
fresh()
for ago in (100, 200, 300, 400, 500):
    use(10, ago)
assert verdict() == "deny"  # requests in a day
fresh()
use(19000, 3600)
assert verdict() == "deny"  # tokens in a day
assert pick.choose("research", 4000).fallbacks == []
fresh()
use(19000, 90000)
for ago in range(10):
    use(0, ago, error="429")
assert verdict() == "allow"  # over a day ago, and refused calls, do not count
assert rate.check(CATALOG["models"][2], "research", 10**6, now)[0] == "allow"  # no limits given
print("a model whose rate limit would refuse the call is skipped or put last: ok")

fresh()
for size in [100] * 8 + [900, 5000]:
    ledger.record("research", "groq/big", 10, size)
assert ledger.high_output("research", "groq/big") == 900 and ledger.average_output("research", "groq/big") == 670
print("the reply estimate for limits is on the high side: ok")

# ---- a model that cannot hold the request is skipped
fresh()
LIMITS.update(rate_limits={}, providers={})
CATALOG["models"][0]["context"], CATALOG["models"][1]["context"] = 8192, 100_000
CATALOG["roles"]["small first"] = ["local/q", "groq/big"]
choice = pick.choose("small first", 4000)
assert [choice.id, *choice.fallbacks] == ["local/q", "groq/big"], choice
choice = pick.choose("small first", 40_000)  # about 13,000 tokens
assert [choice.id, *choice.fallbacks] == ["groq/big"], choice
try:
    pick.choose("small first", 1_000_000)
    raise SystemExit("should have failed")
except RuntimeError as error:
    assert "new chat" in str(error) and "do not fit" in str(error), error
print("a model too small for the request is skipped, with a clear error if none fits: ok")
