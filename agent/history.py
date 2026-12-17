"""Keeps a long chat small enough for every model, the local one included.

A chat app sends the whole chat with every request. shorten() is called before the graph runs:
    1. messages that a saved note covers are replaced by the note
    2. if the chat is still too long, its oldest messages are left out
What the user wrote is never lost in this: the note is about the assistant's replies, which are
most of a chat, and the user's messages are listed word for word beside it.
It never calls a model, so it does not slow the reply. The notes are written by update_note(),
which runs in the background after a reply. The model only writes lines on the messages that have
just become old, and the code adds them under the note so far. (Asked to rewrite the old note as
well, qwen3:8b sometimes only copied it and left out everything new.) A hosted model shortens
the note once it is long: qwen3:8b only copied it.
A note is saved under a fingerprint of the exact messages it covers, so
it is found again when the app sends them again, and not used if one of them was edited.
"""
import asyncio
import hashlib
import logging
import re
import sqlite3
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from agent.models import limit_reply, routes, run_with_fallback

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "notes.db"
SUMMARISE_OVER = 3000  # tokens of chat that no note covers yet: above this a new note is written
KEEP = 1500  # tokens of the newest messages that stay word for word
USER_MAX = 1500  # tokens for the list of the user's old messages. Over it, the longest ones are cut in the middle
NOTE_LIMIT = 500  # tokens a local model may write at once
MERGE_OVER = 1000  # tokens: a longer note is shortened
NOTE_TIMEOUT = 600  # seconds
DROP_OVER = 4500  # tokens of chat, note included. The local model holds 8192, and needs room for tools and pages

SAID = "What the user wrote in the earlier part of this chat, word for word, oldest first. It has been answered already:\n"
NOTE = "Notes on your replies in that part, which are no longer shown. Oldest first: where two lines differ, the later one is right.\n"
DROPPED = (
    "{count} of your older replies are missing from this chat and these notes, because it is too long. "
    "If the user refers to something you cannot see, say so instead of guessing."
)

SUMMARY_PROMPT = """You write notes on the assistant's replies in one part of a chat. The replies will be gone, and the chat goes on from your notes. The user's own messages are kept word for word somewhere else, and are only here so that you can follow the chat.
Go through it reply by reply. Write down what a later question could need: what was found, suggested, worked out or done, with the exact names, numbers, times, dates and prices, and which of it the user then picked or turned down.
Leave out general advice and small talk. Do not say that something is booked, paid or done unless the chat says so. Never add anything that was not said.
Start each line with "- ". Under 200 words in total. Write only the lines."""
MERGE_PROMPT = """These are notes on a chat, oldest first. Make them shorter, but keep every topic, down to the last line.
Keep every name, number, time, date, price, choice, like, dislike and thing still to do. Join lines about the same thing, and where a later line changes an earlier one, keep only the later. Never add anything.
Start each line with "- ". Write only the lines."""

log = logging.getLogger("agent.calls")
_running: set[asyncio.Task] = set()  # asyncio only keeps a weak link to a task, so hold on to it
_one_at_a_time = asyncio.Lock()


def size(messages: list[dict]) -> int:
    """About how many tokens these messages are."""
    return sum(len(m["content"]) for m in messages) // 4


def split(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """(the chat app's own instructions, the chat itself)"""
    return [m for m in messages if m["role"] == "system"], [m for m in messages if m["role"] != "system"]


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB_PATH)
    db.execute("CREATE TABLE IF NOT EXISTS notes (key TEXT PRIMARY KEY, note TEXT, announced INTEGER, at REAL)")
    return db


def _keys(chat: list[dict]) -> list[str]:
    """One fingerprint for each length: of the first message, the first two, and so on."""
    digest, keys = hashlib.sha256(), []
    for message in chat:
        # The length first, so that two messages cannot look like one
        digest.update(f"{message['role']}:{len(message['content'])}:{message['content']}".encode())
        keys.append(digest.hexdigest())
    return keys


def save_note(covered: list[dict], note: str):
    """covered: the chat from its first message up to the last one the note is about."""
    with _connect() as db:
        db.execute("INSERT OR REPLACE INTO notes VALUES (?, ?, 0, ?)", (_keys(covered)[-1], note, time.time()))


def find_note(chat: list[dict], announce: bool = False) -> tuple[int, str, bool]:
    """The note that covers the most of this chat: (how many messages, the note, whether the
    user has not been told of it yet). (0, "", False) if there is none.
    announce=True: the user is being told now."""
    with _connect() as db:
        keys = _keys(chat)
        for count in range(len(keys), 0, -1):
            row = db.execute("SELECT note, announced FROM notes WHERE key = ?", (keys[count - 1],)).fetchone()
            if row:
                if announce:
                    db.execute("UPDATE notes SET announced = 1 WHERE key = ?", (keys[count - 1],))
                return count, row[0], not row[1]
    return 0, "", False


def _said(old: list[dict]) -> tuple[str, bool]:
    """(the user's messages among these as a list, whether any had to be cut)"""
    texts = [m["content"].strip() for m in old if m["role"] == "user"]
    longest = max(map(len, texts), default=0)
    cut, limit = list(texts), USER_MAX * 4
    while sum(map(len, cut)) > USER_MAX * 4 and limit > 100:
        limit //= 2
        # The start and the end of a message say the most: a question often comes after a long paste
        cut = [t if len(t) <= limit else f"{t[: limit // 2]} [...] {t[-limit // 2:]}" for t in texts]
    return "\n".join(f"- {t}" for t in cut), longest > limit


def shorten(messages: list[dict]) -> tuple[list[dict], str]:
    """(the messages to send to the model, what to tell the user or "")"""
    system, chat = split(messages)
    covered, note, new = find_note(chat[:-1], announce=True)  # the newest message is always sent in full
    start, dropped = covered, 0

    def earlier() -> tuple[list[dict], bool]:
        """What stands in for the messages before start."""
        said, cut = _said(chat[:start])
        parts = [SAID + said] if said else []
        parts += [NOTE + note] if note else []
        parts += [DROPPED.format(count=dropped)] if dropped else []
        return ([{"role": "system", "content": "\n\n".join(parts)}] if parts else []), cut

    extra, cut = earlier()
    while start < len(chat) - 1 and (
        size(extra + chat[start:]) > DROP_OVER
        # What is left should not begin with an answer to a question that is gone
        or (dropped or start > covered) and chat[start]["role"] == "assistant"
    ):
        dropped += chat[start]["role"] == "assistant"
        start += 1
        extra, cut = earlier()

    notice = "Older replies were summarised to keep the chat short" if new else ""
    if dropped:
        notice = f"The chat is too long: {dropped} older {'reply was' if dropped == 1 else 'replies were'} left out"
    elif cut and not notice:
        notice = "The chat is too long: your longest older messages were shortened"
    return system + extra + chat[start:], notice


def _old_part(recent: list[dict], keep: int) -> list[dict]:
    """The messages to move into the note: all but the newest keep tokens or so. What stays
    begins with something the user said, and always has the newest message."""
    start = len(recent) - 1
    while start > 0 and size(recent[start - 1:]) <= keep:
        start -= 1
    while start < len(recent) - 1 and recent[start]["role"] != "user":
        start += 1
    return recent[:start]


async def _ask(role: str, prompt: str, text: str) -> str:
    request = [SystemMessage(prompt), HumanMessage(text)]

    async def attempt(candidate):
        model = limit_reply(candidate.model, NOTE_LIMIT).with_config(
            tags=[f"role:{role}", f"model:{candidate.profile.id}"])
        try:
            reply = await asyncio.wait_for(model.ainvoke(request), NOTE_TIMEOUT)
        except asyncio.TimeoutError:
            raise RuntimeError("the summary took too long")  # so that the next model is used, not this one again
        if not str(reply.content).strip():
            raise ValueError("the summary was empty")
        if (reply.response_metadata or {}).get("done_reason") == "length":
            raise ValueError("the summary was cut off")  # the newest facts would be missing
        return str(reply.content).strip()

    return await run_with_fallback(routes(role, request), attempt)


async def _write_note(note: str, old: list[dict]) -> str:
    """The note so far, with lines on these messages added."""
    said = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in old)
    said = re.sub(r"\]\(https?://[^)\s]+\)", "]", said)  # links are long, and a model copies them badly
    added = await _ask("summary", SUMMARY_PROMPT, f"{said}\n\n(End of this part. Now write the notes.)")
    note = f"{note}\n{added}".strip()
    if len(note) // 4 > MERGE_OVER:
        try:
            note = await _ask("shorten", MERGE_PROMPT, note)
        except Exception as error:  # the long note is still good
            log.warning("history: note not shortened (%s: %s)", type(error).__name__, str(error)[:200])
    return note


async def update_note(messages: list[dict], reply: str = ""):
    """Writes a new note if enough of the chat is not covered by one. Called after a reply.
    reply: the one just given. It counts towards the size, because the next request will have it,
    but it is not put in the note yet."""
    reply_size = len(reply) // 4
    _, chat = split(messages)
    async with _one_at_a_time:  # a second message may come while the note for the first is written
        covered, note, _ = find_note(chat[:-1])
        if size(chat[covered:]) + reply_size <= SUMMARISE_OVER:
            return
        old = _old_part(chat[covered:], KEEP - reply_size)
        if not old:
            return
        try:
            save_note(chat[: covered + len(old)], await _write_note(note, old))
        except Exception as error:  # the old note still holds, and the next reply tries again
            log.warning("history: no new note (%s: %s)", type(error).__name__, str(error)[:200])


def update_later(messages: list[dict], reply: str = ""):
    """Starts update_note in the background."""
    task = asyncio.create_task(update_note(messages, reply))
    _running.add(task)
    task.add_done_callback(_running.discard)
