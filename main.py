import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from agent import refs
from agent.graph import build_graph
from agent.mcp import open_mcp_tools
from agent.subagents import make_delegate
from agent.tools import tools
from agent.tools.scheduling.tasks import task_tools
from schemas.chat import (
    ChatChunk,
    ChatRequest,
    ChatResponse,
    Choice,
    ChunkChoice,
    Delta,
    Message,
    ModelInfo,
    ModelList,
)
from scheduler import runner

# The name chat apps see. The LLM behind it is set in agent/graph.py
AGENT_NAME = "local-agent"


# Runs once when the server starts (before yield) and stops (after it)
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with open_mcp_tools() as (mcp_tools, menu):
        # Sub-agents get the same tools as the agent that calls them, and cannot delegate
        chat_delegate = make_delegate(tools + task_tools, mcp_tools, menu)
        app.state.graph = build_graph(tools + task_tools + [chat_delegate], mcp_tools, menu)
        # Scheduled runs get no task tools, so a task cannot create more tasks
        task_delegate = make_delegate(tools, mcp_tools, menu)
        runner.start(build_graph(tools + [task_delegate], mcp_tools, menu))
        yield  # the MCP servers stay connected while the app runs
        runner.scheduler.shutdown()


app = FastAPI(lifespan=lifespan)


@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI!"}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/v1/models")
def list_models() -> ModelList:
    return ModelList(data=[ModelInfo(id=AGENT_NAME)])


async def stream_reply(messages: list[dict]):
    """Run the graph and pass the reply on piece by piece."""
    chat_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def event(delta: Delta, finish_reason=None) -> str:
        choice = ChunkChoice(delta=delta, finish_reason=finish_reason)
        chunk = ChatChunk(id=chat_id, created=created, model=AGENT_NAME, choices=[choice])
        return f"data: {chunk.model_dump_json()}\n\n"  # server-sent events format

    yield event(Delta(role="assistant"))
    last_id = None  # which message the latest piece belonged to
    refs.begin()
    said = []
    try:
        # "messages" mode hands over the model's text as it is being written
        async for message, info in app.state.graph.astream(
            {"messages": messages}, stream_mode="messages"
        ):
            # The model's words and the finished cards; tool results stay inside the agent
            if info["langgraph_node"] in ("model",) and message.content:
                # A blank line between one message and the next
                gap = "\n\n" if last_id and message.id != last_id else ""
                last_id = message.id
                said.append(gap + message.content)
                yield event(Delta(content=gap + message.content))
    except Exception as error:
        yield event(Delta(content=f"The agent hit an error: {error}"))
    footer = refs.sources_footer("".join(said))
    if footer:
        yield event(Delta(content=footer))
    yield event(Delta(), finish_reason="stop")
    yield "data: [DONE]\n\n"


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest):
    messages = [message.model_dump() for message in request.messages]
    if request.stream:
        return StreamingResponse(stream_reply(messages), media_type="text/event-stream")

    # Run the graph; it returns the final state, with the reply added last
    refs.begin()
    result = await app.state.graph.ainvoke({"messages": messages})
    reply = refs.reply_text(result["messages"])
    reply += refs.sources_footer(reply)

    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=AGENT_NAME,
        choices=[Choice(message=Message(role="assistant", content=reply))],
    )
