"""Runs every test_*.py, each in its own process:  venv/bin/python tests/run.py"""
import subprocess
import sys
from pathlib import Path

failed = []
for test in sorted(Path(__file__).parent.glob("test_*.py")):
    print(f"== {test.name}", flush=True)
    result = subprocess.run([sys.executable, str(test)], capture_output=True, text=True)
    print("\n".join(line for line in result.stdout.splitlines() if line.endswith(": ok")))
    if result.returncode:
        failed.append(test.name)
        print(result.stderr[-2500:])
print("FAILED: " + ", ".join(failed) if failed else "all tests passed")
sys.exit(bool(failed))
