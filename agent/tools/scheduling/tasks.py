import uuid
from datetime import datetime, timedelta
from typing import Literal

from apscheduler.jobstores.base import JobLookupError
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from langchain_core.tools import tool

from scheduler.runner import read_results, run_task, scheduler

WEEKDAYS = {"daily": "*", "weekdays": "mon-fri"}


@tool
def schedule_task(
    prompt: str,
    repeat: Literal["once", "daily", "weekdays", "weekly"],
    at: str = "",
    in_minutes: int = 0,
    day: Literal["", "mon", "tue", "wed", "thu", "fri", "sat", "sun"] = "",
    date: str = "",
) -> str:
    """Schedule a task for later.

    prompt: what to do when it runs, complete on its own, without the timing words.
    at: 24-hour "HH:MM". morning=08:00, noon=12:00, afternoon=14:00, evening=18:00.
    in_minutes: for "once" only, to run this many minutes from now.
    day: needed for "weekly". date: "YYYY-MM-DD", only for "once" on a later day.
    """
    # The model picks simple values and this code builds the schedule
    try:
        now = datetime.now()
        if repeat == "once" and in_minutes > 0:
            trigger = DateTrigger(now + timedelta(minutes=in_minutes))
            when = f"once, in {in_minutes} minutes"
        else:
            clock = datetime.strptime(at, "%H:%M")
            if repeat == "once":
                day_of_run = datetime.strptime(date, "%Y-%m-%d") if date else now
                run_at = day_of_run.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
                if run_at <= now and not date:
                    run_at += timedelta(days=1)  # that time has passed today
                if run_at <= now:
                    return "Not scheduled: that date and time are in the past."
                trigger = DateTrigger(run_at)
                when = f"once, {run_at:%A %d %B} at {at}"
            else:
                if repeat == "weekly" and not day:
                    return "Not scheduled: a weekly task needs a day."
                days = day if repeat == "weekly" else WEEKDAYS[repeat]
                trigger = CronTrigger(day_of_week=days, hour=clock.hour, minute=clock.minute)
                when = f"{repeat}{' on ' + day if repeat == 'weekly' else ''} at {at}"
    except ValueError:
        return 'Not scheduled: use "HH:MM" for at and "YYYY-MM-DD" for date.'

    task_id = uuid.uuid4().hex[:8]
    # The task gets its own id, so that each result can be filed under it
    job = scheduler.add_job(run_task, trigger, args=[prompt, task_id], id=task_id, name=when)
    return f"Scheduled ({when}). id={job.id}. Next run: {job.next_run_time:%A %d %B %H:%M}"


@tool
def list_tasks() -> str:
    """List the scheduled tasks, with their ids and next run times."""
    lines = [
        f"id={job.id} | {job.name} | next run {job.next_run_time:%A %d %B %H:%M} | {job.args[0]}"
        for job in scheduler.get_jobs()
    ]
    return "\n".join(lines) or "No tasks are scheduled."


@tool
def cancel_task(task_id: str) -> str:
    """Cancel a scheduled task by its id (see list_tasks)."""
    try:
        scheduler.remove_job(task_id)
    except JobLookupError:
        return f"There is no task with id {task_id}."
    return f"Cancelled task {task_id}."


@tool
def get_task_results(task_id: str = "") -> str:
    """Show what scheduled tasks produced.

    Leave task_id empty for the latest result of each task,
    or give one to see that task's last 5 runs.
    """
    grouped = {}
    for run in read_results():
        key = run.get("task_id") or run["task"]
        runs = grouped.pop(key, [])  # re-inserting keeps the most recent task last
        grouped[key] = [*runs, run]

    if task_id:
        chosen = grouped.get(task_id, [])[-5:]
    else:
        chosen = [runs[-1] for runs in grouped.values()][-10:]

    lines = [
        f"id={r.get('task_id', '')} | {r['finished']} | {r['task']}\n{r['result'][:400]}"
        for r in chosen
    ]
    return "\n\n".join(lines) or "No results found."


task_tools = [schedule_task, list_tasks, cancel_task, get_task_results]
