"""Run the same query through every search provider that is set up.

    venv/bin/python -m scripts.compare_search "best websites for events in Toronto"
"""
import os
import sys
import time

from dotenv import load_dotenv

from agent.tools.general.search import format_results, search

load_dotenv()
query = " ".join(sys.argv[1:]) or "latest Ollama release"
for provider, key in [("ddg", None), ("tavily", "TAVILY_API_KEY"), ("brave", "BRAVE_API_KEY")]:
    if key and not os.getenv(key):
        print(f"\n===== {provider}: off, {key} is not set in .env")
        continue
    start = time.time()
    try:
        text = format_results(search(query, provider)) or "No results found."
    except Exception as error:
        text = f"FAILED: {error}"
    print(f"\n===== {provider}: {time.time() - start:.1f}s, {len(text)} characters")
    print(text)
