"""Long chats: old messages are replaced by a saved note, or left out, and the user is told."""
import asyncio
import json
import time

import common
from fastapi.testclient import TestClient

import agent.graph as graph_module
import main
from agent import history
from agent.history import DROP_OVER, save_note, shorten, size


def chat(turns, length=400):
    out = []
    for n in range(turns):
        out += [{"role": "user", "content": f"q{n} " + "x" * 60}, {"role": "assistant", "content": f"a{n} " + "y" * (2 * length - 60)}]
    return [*out, {"role": "user", "content": "the new question"}]


short = [{"role": "system", "content": "be nice"}, *chat(3)]
assert shorten(short) == (short, "")
print("a short chat is not changed: ok")

long = [{"role": "system", "content": "be nice"}, *chat(40, 740)]
out, notice = shorten(long)
assert out[0]["content"] == "be nice" and "are missing" in out[1]["content"], out[:2]
assert out[2]["role"] == "user" and out[-1] == long[-1] and out[2:] == long[-len(out[2:]):]
assert 0.6 * DROP_OVER < size(out[1:]) <= DROP_OVER
left_out = (len(long) - 1 - len(out[2:])) // 2  # the replies: what the user wrote is still there
assert f"{left_out} older replies" in notice and f"{left_out} of your older replies" in out[1]["content"], notice
assert all(f"q{n} " in out[1]["content"] for n in range(left_out)) and "a0 " not in out[1]["content"]
huge = [{"role": "user", "content": "z" * 100_000}]
assert shorten(huge) == (huge, "")  # one big message is kept: the router picks a model it fits
print("without a note the oldest messages are left out: ok")

save_note(long[1:61], "NOTE ONE")
out, notice = shorten(long)
assert "NOTE ONE" in out[1]["content"] and out[2:] == long[61:] and "summarised" in notice, notice
assert shorten(long)[1] == ""  # only said once
longer = [*long, {"role": "assistant", "content": "a"}, {"role": "user", "content": "next"}]
assert shorten(longer)[0][2:] == longer[61:]  # still found when the chat grows
save_note(long[1:71], "NOTE TWO")
out, notice = shorten(longer)
assert "NOTE TWO" in out[1]["content"] and out[2:] == longer[71:] and "summarised" in notice
edited = [dict(m) for m in longer]
edited[65]["content"] = "edited"
assert "NOTE ONE" in shorten(edited)[0][1]["content"]  # the note before the edit still holds
edited[5]["content"] = "edited"
assert "NOTE" not in shorten(edited)[0][1]["content"]
print("a note replaces what it covers, the longest one wins, an edit makes it unused: ok")

save_note(chat(5, 900)[:4], "NOTE THREE")
out, notice = shorten(chat(40, 900))
assert "NOTE THREE" in out[0]["content"] and "are missing" in out[0]["content"] and "left out" in notice
print("a note and left out messages together: ok")

# what the user wrote is never lost, however long the replies are
facts = "I'm Priya, I live in Detroit and my brother Sam uses a wheelchair."
talk = [{"role": "user", "content": facts}, {"role": "assistant", "content": "long reply " * 900},
        {"role": "user", "content": "Let's take the train."}, {"role": "assistant", "content": "longer reply " * 1500},
        {"role": "user", "content": "Where do I live?"}]
out, notice = shorten(talk)
assert f"- {facts}\n- Let's take the train." in out[0]["content"] and out[1:] == talk[-1:], out
assert "2 older replies were left out" in notice, notice
save_note(talk[:4], "a note that forgot Detroit")
out, notice = shorten(talk)
assert facts in out[0]["content"] and "a note that forgot Detroit" in out[0]["content"] and "summarised" in notice
paste = [{"role": "user", "content": "START " + "p" * 30_000 + " END"}, *talk]
paste[1:1] = [{"role": "assistant", "content": "ok"}]
out, notice = shorten(paste)
assert "START" in out[0]["content"] and " END" in out[0]["content"] and facts in out[0]["content"]
assert size(out) <= DROP_OVER
print("what the user wrote stays word for word, only a huge message is cut: ok")

# ---- writing the notes
from agent.models import Profile, Route

asked, seen_roles = [], []


def write(model, messages, kwargs):
    asked.append((model.role, messages[1].content))
    if model.role == "bad":
        raise ValueError("down")
    if messages[0].content == history.MERGE_PROMPT:
        return "MERGED", []
    return f"NOTE {len(asked)}", []


def writers(*names):
    def routes(role, messages=(), tools=()):
        seen_roles.append(role)
        return [Route(common.ScriptedModel(reply=write, role=n), Profile("fake", id=n)) for n in names]

    history.routes = routes


writers("good")
update = lambda messages: asyncio.run(history.update_note(messages))
update(chat(10, 500))  # about 2,500 tokens
assert asked == []
talk = chat(13, 500)
talk[0]["content"] += " [details](https://x.test/very-long)"
update(talk)
assert len(asked) == 1 and "x.test" not in asked[0][1], asked
out, notice = shorten(talk)
kept = out[1:]
assert "NOTE 1" in out[0]["content"] and "summarised" in notice and kept[0]["role"] == "user" and kept == talk[-len(kept):]
assert 1000 < size(kept) <= history.KEEP
assert f"a{(len(talk) - len(kept)) // 2 - 1} " in asked[0][1] and kept[0]["content"] not in asked[0][1]  # nothing lost or doubled
update(talk)
assert len(asked) == 1  # nothing new to add
more = [*talk, {"role": "assistant", "content": "ok"}, *[{**m, "content": "later " + m["content"]} for m in chat(8, 500)]]
update(more)
assert len(asked) == 2 and "NOTE 1" not in asked[1][1] and "q0 " not in asked[1][1].split("later")[0]
assert kept[0]["content"] in asked[1][1]  # goes on exactly where the last note ended
assert "NOTE 1\nNOTE 2" in shorten(more)[0][0]["content"]  # the code keeps the old lines
print("a note is written above the limit, and later ones are added to it: ok")

save_note(chat(20, 540)[:4], "- a long note\n" * 400)
count = len(asked)
update(chat(20, 540))
assert len(asked) == count + 2 and shorten(chat(20, 540))[0][0]["content"].endswith("\nMERGED")
assert seen_roles[-1] == "shorten" and seen_roles[-2] == "summary"
del asked[2:]
print("a long note is shortened: ok")

few = chat(3, 560)  # under the limit, but not with the long reply that has just been given
update(few)
assert len(asked) == 2
asyncio.run(history.update_note(few, "r" * 10_000))
assert len(asked) == 3 and history.find_note(few)[0] == 6  # all but the newest question
del asked[2:]
print("the reply just given counts towards the limit: ok")

writers("bad", "good")
update(chat(14, 510))
assert [a[0] for a in asked[2:]] == ["bad", "good"] and "NOTE 4" in shorten(chat(14, 510))[0][0]["content"]
writers("bad")
update(chat(14, 520))
assert shorten(chat(14, 520)) == (chat(14, 520), "")  # no note, and no error


async def twice():
    await asyncio.gather(history.update_note(chat(14, 530)), history.update_note(chat(14, 530)))


writers("good")
before = len(asked)
asyncio.run(twice())
assert len(asked) == before + 1
print("if a model fails the next writes it, if all fail nothing breaks, one note at a time: ok")

seen = {}


def reply(model, messages, kwargs):
    seen["messages"] = [str(m.content) for m in messages]
    return "hello there", []


common.use_model(graph_module, reply)
main.app.state.graph = graph_module.build_graph([])
client = TestClient(main.app)


def stream(messages):
    body = {"model": "local-agent", "messages": messages, "stream": True}
    text = client.post("/v1/chat/completions", json=body).text
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]


chunks = stream(chat(40, 700))
assert len(seen["messages"]) < 30 and seen["messages"][-1] == "the new question"
events = [c["event"] for c in chunks if "event" in c]
assert len(events) == 1 and events[0]["type"] == "status" and "left out" in events[0]["data"]["description"], events
assert all(c["choices"] for c in chunks)  # still an ordinary chunk for other apps
text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
assert text == "hello there", text  # the notice is not in the reply
assert not any("event" in c for c in stream(chat(2)))
body = {"model": "local-agent", "messages": chat(40, 700)}
assert client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]["content"] == "hello there"
print("the model gets the short chat, the app gets a status line outside the reply: ok")

# ---- through the endpoint: the note is made after the reply, and used by the next request
def slow(model, messages, kwargs):
    time.sleep(0.5)
    return "BACKGROUND NOTE", []


history.routes = lambda role, messages=(), tools=(): [Route(common.ScriptedModel(reply=slow), Profile("fake"))]


async def endpoint():
    import httpx
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as web:
        for streamed, length in ((True, 600), (False, 610)):
            body = {"model": "local-agent", "messages": chat(12, length), "stream": streamed}
            start = time.time()
            first = (await web.post("/v1/chat/completions", json=body)).text
            assert time.time() - start < 0.4 and "summarised" not in first  # the reply did not wait
            await asyncio.gather(*history._running)
            second = (await web.post("/v1/chat/completions", json=body)).text
            assert any("BACKGROUND NOTE" in m for m in seen["messages"])
            assert ("summarised" in second) == streamed
            await asyncio.gather(*history._running)


asyncio.run(endpoint())
print("the note is written after the reply, and the next request uses it: ok")
