import asyncio
import json
from datetime import datetime
from pathlib import Path

from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from agent import refs
from agent.answer import reply_text

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_FILE = DATA_DIR / "results.jsonl"  # one finished run per line

scheduler = AsyncIOScheduler(
    # Tasks are saved here, so they survive a restart
    jobstores={"default": SQLAlchemyJobStore(url=f"sqlite:///{DATA_DIR / 'tasks.db'}")},
    job_defaults={
        "misfire_grace_time": 3600,  # still run a task missed by under an hour
        "coalesce": True,            # several missed runs become one
    },
)

_graph = None  # the agent that runs tasks, handed over at startup


def start(graph):
    global _graph
    _graph = graph
    scheduler.start()


async def run_task(prompt: str, task_id: str = ""):
    """Called by the scheduler when a task is due."""
    message = f"This is a scheduled task. Do it now: {prompt}"
    since = refs.mark()
    try:
        state = await asyncio.wait_for(
            _graph.ainvoke(
                {"messages": [{"role": "user", "content": message}]},
                {"recursion_limit": 12},  # stops a model that keeps calling tools
            ),
            timeout=600,
        )
        result = reply_text(state["messages"])
        result += refs.sources_footer(result, since)
    except Exception as error:
        result = f"FAILED: {type(error).__name__}: {error}"

    finished = datetime.now().strftime("%A %d %B %H:%M")
    with RESULTS_FILE.open("a") as file:
        file.write(json.dumps({"finished": finished, "task_id": task_id, "task": prompt, "result": result}) + "\n")


def read_results() -> list[dict]:
    """Every finished run, oldest first."""
    if not RESULTS_FILE.exists():
        return []
    return [json.loads(line) for line in RESULTS_FILE.read_text().splitlines()]
