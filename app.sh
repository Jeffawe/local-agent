#!/usr/bin/env bash
# Starts and stops everything the agent needs: Ollama, the agent itself and Open WebUI.
#
#   ./app.sh start     start what is not running yet
#   ./app.sh stop      stop what this script started
#   ./app.sh restart   restart the agent only (after a code or .env change)
#   ./app.sh status    what is running
#   ./app.sh logs      follow the agent's log (./app.sh logs ollama for Ollama's)
#
# An Ollama or agent that you started yourself is used, but never stopped.
cd "$(dirname "$(readlink -f "$0")")" || exit 1

RUN=data/run  # logs, and the process ids of what was started here
mkdir -p "$RUN"
OLLAMA_URL=http://127.0.0.1:11434
AGENT_URL=http://127.0.0.1:8000/health
WEBUI_URL=http://127.0.0.1:3000

up() { curl -sf -o /dev/null --max-time 2 "$1"; }

# Whether the process started here as $1 is still running. The command is checked too,
# because the system can give an old process id to another program
ours() {
  local pid
  pid=$(cat "$RUN/$1.pid" 2>/dev/null) && [ -n "$pid" ] && ps -p "$pid" -o args= 2>/dev/null | grep -q "$2"
}

# start_one NAME MATCH URL COMMAND...
start_one() {
  local name=$1 match=$2 url=$3
  shift 3
  if up "$url"; then
    echo "$name: already running"
    return
  fi
  # setsid: keeps it running after this terminal is closed
  setsid "$@" >"$RUN/$name.log" 2>&1 </dev/null &
  echo $! >"$RUN/$name.pid"
  for _ in $(seq 60); do
    if up "$url"; then
      echo "$name: started"
      return
    fi
    if ! kill -0 "$(cat "$RUN/$name.pid")" 2>/dev/null; then
      break  # it ended by itself
    fi
    sleep 1
  done
  echo "$name: did not start. The end of $RUN/$name.log:"
  tail -n 15 "$RUN/$name.log"
  stop_one "$name" "$match" "$url" >/dev/null
  return 1
}

# stop_one NAME MATCH URL
stop_one() {
  local name=$1 match=$2 url=$3 pid
  if ! ours "$name" "$match"; then
    rm -f "$RUN/$name.pid"
    if up "$url"; then
      echo "$name: running, but not started by this script, so left alone"
    else
      echo "$name: not running"
    fi
    return
  fi
  pid=$(cat "$RUN/$name.pid")
  kill "$pid"
  for _ in $(seq 20); do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  kill -9 -- "-$pid" 2>/dev/null  # whatever is left of it and its helpers
  rm -f "$RUN/$name.pid"
  echo "$name: stopped"
}

webui_running() { [ -n "$(podman ps --quiet --filter 'name=^open-webui$' 2>/dev/null)" ]; }

start_agent() {
  start_one agent "uvicorn main:app" "$AGENT_URL" \
    venv/bin/uvicorn main:app --port 8000 --timeout-graceful-shutdown 5
}

case "$1" in
  start)
    # The agent can work without Ollama (with hosted models), so carry on if it fails
    start_one ollama "ollama serve" "$OLLAMA_URL" ollama serve
    start_agent || exit 1
    if up "$WEBUI_URL" || webui_running; then
      echo "open-webui: already running"
    elif ! command -v podman >/dev/null; then
      echo "open-webui: not started, because Podman is not installed. Start it yourself (see README.md)"
      exit 0
    else
      ./openwebui.sh >"$RUN/open-webui.log" 2>&1 || { echo "open-webui: did not start:"; tail -n 5 "$RUN/open-webui.log"; exit 1; }
      echo "open-webui: started (the page can take a minute to appear)"
    fi
    echo "Open $WEBUI_URL"
    ;;
  stop)
    if webui_running; then
      podman stop open-webui >/dev/null && echo "open-webui: stopped"
    elif up "$WEBUI_URL"; then
      echo "open-webui: running, but not started by this script, so left alone"
    else
      echo "open-webui: not running"
    fi
    stop_one agent "uvicorn main:app" "$AGENT_URL"
    stop_one ollama "ollama serve" "$OLLAMA_URL"
    ;;
  restart)
    stop_one agent "uvicorn main:app" "$AGENT_URL"
    start_agent
    ;;
  status)
    up "$OLLAMA_URL" && echo "ollama: running" || echo "ollama: not running"
    up "$AGENT_URL" && echo "agent: running" || echo "agent: not running"
    if up "$WEBUI_URL"; then echo "open-webui: running at $WEBUI_URL"
    elif webui_running; then echo "open-webui: starting"
    else echo "open-webui: not running"; fi
    ;;
  logs)
    tail -n 50 -f "$RUN/${2:-agent}.log"
    ;;
  *)
    sed -n '4,8s/^# *//p' "$0"
    exit 1
    ;;
esac
