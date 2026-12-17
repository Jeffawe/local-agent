# local-agent

A small agent that runs on your own machine, with local (Ollama) and hosted models that can use tools, connect to MCP servers and run scheduled tasks. It is built with FastAPI and LangGraph and exposes an OpenAI-style API, so any chat app can talk to it. [Open WebUI](https://github.com/open-webui/open-webui) is the one set up here.

## How it works

```
chat app → FastAPI → LangGraph:  model ⇄ tools
```

- The **model** decides which tool to call. Which model makes each call is decided by the model router (`router/`, used from `agent/models.py`), by role: see `roles` in `router/catalog.json`. The main model is hosted (OpenRouter, then Groq) and the `events` sub-agent is the local `qwen3:8b`. With no keys in `.env`, everything runs locally. **With keys, your chats are sent to those providers.** Every model call is recorded with its tokens and cost in `data/ledger.db`. The `router/` folder holds the catalog of models (`catalog.json`, with prices), spending limits (`limits.json`) and the checks that decide which model is used.
- **Finder tools** (such as `find_events`) read a list of pages and pull out items in code. The model only sees a short numbered list and picks the numbers worth showing. The code then prints the full details and links, so the model never retypes them. That keeps replies fast on a CPU.
- **Numbers instead of text.** Search results and found items are kept by number (`agent/refs.py`). The model reads a short form, writes only the number, and the code adds the links: a Sources list under the reply, or the full event cards. It never has to write a link.
- **MCP servers** are listed in `mcp_servers.json`. Above ten MCP tools, a `load_tool` menu loads them on request.
- **Scheduled tasks** are saved in `data/` and survive a restart. The model can create, list and cancel them.

## Setup

You need Python, [Ollama](https://ollama.com), Node (for the filesystem MCP server) and Podman (for Open WebUI).

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
ollama pull qwen3:8b
cp .env.example .env     # then fill in what you want
```

Settings in `.env`: `USER_LOCATION` (your city), `SEARCH_REGION`, `SEARCH_PROVIDER` (`ddg`, `tavily` or `brave`) and the search keys. `.env` is never committed.

## Run

```bash
./app.sh start      # Ollama, the agent and Open WebUI, then open http://127.0.0.1:3000
./app.sh stop
./app.sh restart    # only the agent, after a code or .env change
./app.sh status
./app.sh logs       # the agent's log: every model call, with its model and time
```

Or start each one yourself: `ollama serve`, `venv/bin/uvicorn main:app --port 8000` and `./openwebui.sh`.

## Tools

| Tool | What it does |
|---|---|
| `get_current_time` | the date and time |
| `web_search`, `read_page` | search the web (results are numbered), read one page by its number or link |
| `find_events` | events in a city, from the sites in `event_sources.json` plus any the model finds with `web_search` |
| `read_events` | the events on one page, given a link or a search result number |
| `save_items`, `save_file` | write found items, or your own text, to `workspace/` |
| `schedule_task`, `list_tasks`, `cancel_task`, `get_task_results` | scheduled tasks |
| `delegate` | hands a part of a request to a sub-agent; several run at once |
| filesystem MCP | read files and list folders in `workspace/` |

The agent's file tools can only reach the `workspace/` folder.

## Adding tools

- **General tool:** add a `@tool` function under `agent/tools/general/` and list it in that folder's `__init__.py`.
- **Specific tool:** add a file under `agent/tools/specific/` with a class that extends `FinderTool` (writes `links`, `extract`, `line` and `card`) or `SpecificTool`. It is found automatically. Set `active = False` to switch it off.
- **Event sites:** add URLs per city to `event_sources.json`. `{when}` becomes `this-weekend`, `next-week` and so on.
- **MCP server:** add it to `mcp_servers.json`. Keep keys in `.env` and name them with `env_from`.

## Tests

The tests use a fake model and fake web pages, so they are quick and free:

```
venv/bin/python tests/run.py
```

`tests/startup.py` also starts the real app, and `tests/real_run.py "your question"` runs a real model.

## Limits

- Runs slowly on a CPU, mostly while the model writes. A request that finds and saves events took about a minute and a quarter in testing.
- After a finder tool returns items, the reply ends there unless the model names one more tool to call.
- With more than ten MCP tools, `qwen3:8b` did not use the `load_tool` menu reliably.
