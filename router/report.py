"""Shows what was spent. Run:  venv/bin/python -m router.report [days]   (default 1)"""
import sys
import time

from router import ledger

days = float(sys.argv[1]) if len(sys.argv) > 1 else 1
rows = ledger.report(time.time() - days * 86400)
print(f"{'provider':11} {'model':30} {'role':9} {'calls':>5} {'tokens in':>10} {'tokens out':>10} {'dollars':>9}")
for provider, model_id, role, calls, tokens_in, tokens_out, dollars in rows:
    print(f"{provider:11} {model_id:30} {role:9} {calls:>5} {tokens_in:>10} {tokens_out:>10} {dollars:>9.4f}")
print(f"{'total':58} {sum(r[3] for r in rows):>5} {sum(r[4] for r in rows):>10} {sum(r[5] for r in rows):>10} {sum(r[6] for r in rows):>9.4f}")
