"""The OpenAI-compatible API (docs/spec.md 3)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Coroutine, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import trace
from opentelemetry.metrics import Counter
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, ValidationError
from pydantic_ai.messages import (
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.instrumented import InstrumentationSettings

import pg_retrieve_agent
from pg_retrieve_agent import turn as turns
from pg_retrieve_agent.citations import without_marks
from pg_retrieve_agent.config import AgentConfig, Config
from pg_retrieve_agent.errors import ApiError, invalid
from pg_retrieve_agent.identity import Caller, Identity
from pg_retrieve_agent.store import Store, new_id
from pg_retrieve_agent.text import clean

KEEPALIVE_S = 15.0
"""Sent as an SSE comment, so that a proxy does not close a stream while a model thinks."""
TITLE_CHARS = 80

IGNORED = {"include", "prompt_cache_key", "safety_identifier", "stream_options", "user"}
"""Accepted without effect: they do not change what the agent does."""


@dataclass
class Service:
    config: Config
    identity: Identity
    store: Store
    models: dict[str, Model]
    instrumentation: InstrumentationSettings
    shortened: Counter  # passages that the output guard cut
    running: set[asyncio.Task[None]] = field(default_factory=set)

    storing: set[asyncio.Task[Any]] = field(default_factory=set)
    """Not cancelled at shutdown, but waited for."""

    def keep(self, work: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(work)
        self.storing.add(task)
        task.add_done_callback(self.storing.discard)
        return task

    def track(self, task: asyncio.Task[None]) -> None:
        self.running.add(task)
        task.add_done_callback(self.running.discard)


def service(request: Request) -> Service:
    svc: Service = request.app.state.service
    return svc


ServiceDep = Annotated[Service, Depends(service)]


async def caller(request: Request, svc: ServiceDep) -> Caller:
    return await svc.identity.caller(request.headers.get("authorization"))


CallerDep = Annotated[Caller, Depends(caller)]

router = APIRouter()


# request bodies ----------------------------------------------------------------------


Metadata = Annotated[
    dict[
        Annotated[str, Field(max_length=64)],
        Annotated[str, Field(max_length=512)],
    ],
    Field(max_length=16),
]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InputText(Body):
    type: Literal["input_text"]
    text: str


class InputMessage(Body):
    type: Literal["message"] = "message"
    role: Literal["user"]
    content: str | list[InputText]
    id: str | None = None
    status: str | None = None

    def text(self) -> str:
        return _text(self.content)


class AnswerText(BaseModel):
    """Text of an earlier answer; its annotations and other fields are not used."""

    type: Literal["output_text", "input_text"]
    text: str


class Answer(BaseModel):
    type: Literal["message"] = "message"
    role: Literal["assistant"]
    content: str | list[AnswerText]

    def text(self) -> str:
        return without_marks(_text(self.content))


class Unused(BaseModel):
    """What a client may send back of an earlier turn, but the model is not shown."""

    type: Literal["mcp_call", "mcp_list_tools", "reasoning"]


UNUSED = ("mcp_call", "mcp_list_tools", "reasoning")


def _text(content: str | Sequence[InputText | AnswerText]) -> str:
    return content if isinstance(content, str) else "\n".join(c.text for c in content)


def _kind(item: Any) -> str:
    if isinstance(item, dict) and item.get("type") in UNUSED:
        return "[unused]"
    if isinstance(item, dict) and item.get("role") == "assistant":
        return "[answer]"
    return "[question]"


InputItem = Annotated[
    Annotated[InputMessage, Tag("[question]")]
    | Annotated[Answer, Tag("[answer]")]
    | Annotated[Unused, Tag("[unused]")],
    Discriminator(_kind),
]
"""The brackets keep the tags out of error messages, see `_is_branch`."""


class ConversationRef(Body):
    id: str


class ResponseRequest(Body):
    model: str
    input: str | list[InputItem]
    stream: bool = False
    store: bool = True
    previous_response_id: str | None = None
    conversation: str | ConversationRef | None = None
    metadata: Metadata = {}
    max_output_tokens: int | None = Field(None, ge=16)

    def _asked_from(self) -> int:
        """Where the question begins: after the last item that is not a user message."""
        at = len(self.input)
        while at and isinstance(self.input[at - 1], InputMessage):
            at -= 1
        return at

    def has_history(self) -> bool:
        return not isinstance(self.input, str) and self._asked_from() > 0

    def question(self) -> str:
        """The user messages after the last answer."""
        if isinstance(self.input, str):
            return self.input.strip()
        asked = self.input[self._asked_from() :]
        return "\n\n".join(i.text() for i in asked if isinstance(i, InputMessage)).strip()

    def history(self) -> list[ModelMessage]:
        """The questions and answers before, taking turns and starting with a question."""
        said: list[tuple[bool, str]] = []
        for item in self.input[: self._asked_from()]:
            if not isinstance(item, InputMessage | Answer) or not (text := item.text().strip()):
                continue
            asks = isinstance(item, InputMessage)
            if said and said[-1][0] == asks:
                said[-1] = (asks, f"{said[-1][1]}\n\n{text}")
            elif said or asks:
                said.append((asks, text))
        return [
            ModelRequest(parts=[UserPromptPart(text)])
            if asks
            else ModelResponse(parts=[TextPart(text)])
            for asks, text in said
        ]


class ConversationRequest(Body):
    metadata: Metadata = {}


async def read[T: Body](request: Request, model: type[T], *, optional: bool = False) -> T:
    """Parse a body; the first problem is reported by name, as OpenAI does."""
    limit = request.app.state.service.config.limits.max_request_bytes
    raw = bytearray()
    async for piece in request.stream():
        raw += piece
        if len(raw) > limit:
            raise ApiError(413, "request_too_large", f"the body is longer than {limit} bytes")
    try:
        data = clean(json.loads(raw)) if raw or not optional else {}
    except ValueError as exc:
        raise invalid("the body is not valid JSON", code="invalid_json") from exc
    if not isinstance(data, dict):
        raise invalid("the body must be a JSON object")
    data = {k: v for k, v in data.items() if v is not None and k not in IGNORED}
    if data.get("tools") == []:
        del data["tools"]
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        err = max(exc.errors(), key=lambda e: len(e["loc"]))  # the deepest, in a union
        param = ".".join(str(p) for p in err["loc"] if not _is_branch(p))
        if err["type"] == "extra_forbidden":
            raise invalid(
                f"{param}: not supported by this service", param, "unsupported_parameter"
            ) from exc
        raise invalid(f"{param}: {err['msg']}", param) from exc


def _is_branch(part: int | str) -> bool:
    """Pydantic names the branch of a union in the location, such as `list[InputMessage]`."""
    return isinstance(part, str) and (part in ("str", "ConversationRef") or "[" in part)


# agents ------------------------------------------------------------------------------


def may_use(agent: AgentConfig, who: Caller) -> bool:
    return agent.groups is None or not who.groups.isdisjoint(agent.groups)


@router.get("/models")
async def models(svc: ServiceDep, who: CallerDep) -> dict[str, Any]:
    data = [_model(n, a) for n, a in svc.config.agents.items() if may_use(a, who)]
    return {"object": "list", "data": data}


@router.get("/models/{name}")
async def model(name: str, svc: ServiceDep, who: CallerDep) -> dict[str, Any]:
    return _model(name, _agent(svc, who, name))


def _model(name: str, agent: AgentConfig) -> dict[str, Any]:
    return {
        "id": name,
        "object": "model",
        "created": 0,
        "owned_by": "pg-retrieve-agent",
        "pg_retrieve": {"title": agent.title or name},
    }


def _agent(svc: Service, who: Caller, name: str) -> AgentConfig:
    agent = svc.config.agents.get(name)
    if agent is None or not may_use(agent, who):
        raise ApiError(404, "model_not_found", f"there is no model {name!r}", param="model")
    return agent


@router.get("/info")
async def info(svc: ServiceDep, who: CallerDep) -> dict[str, Any]:
    chat = svc.config.models.chat
    return {
        "service": "pg-retrieve-agent",
        "version": pg_retrieve_agent.__version__,
        "config_hash": svc.config.config_hash,
        "agents": {
            n: {
                "model": chat[a.model].model,
                "collections": a.collections,
                "servers": {s: svc.config.servers[s].scope for s in a.servers},
            }
            for n, a in svc.config.agents.items()
            if may_use(a, who)
        },
        "limits": svc.config.limits.model_dump(),
        "usage": await svc.store.usage(who.principal),
        "telemetry": {"capture_content": svc.config.telemetry.capture_content},
    }


# responses ---------------------------------------------------------------------------


@router.post("/responses")
async def create_response(request: Request, svc: ServiceDep, who: CallerDep) -> Response:
    asked = await read(request, ResponseRequest)
    agent = _agent(svc, who, asked.model)
    question = asked.question()
    limits = svc.config.limits
    if not question:
        raise invalid("input: there is no text", "input")
    if len(question) > limits.max_input_chars:
        raise invalid(f"input: longer than {limits.max_input_chars} characters", "input")
    if asked.conversation is not None and asked.previous_response_id is not None:
        raise invalid("give conversation or previous_response_id, not both", "conversation")
    conversation = asked.conversation
    if isinstance(conversation, ConversationRef):
        conversation = conversation.id
    history = asked.has_history()
    if history and (conversation or asked.previous_response_id):
        raise invalid(
            "input: send either the history or what it continues, not both; with conversation"
            " or previous_response_id only the new question is needed",
            "input",
        )
    store = asked.store and not history
    tokens = min(asked.max_output_tokens or limits.max_output_tokens, limits.max_output_tokens)
    response = turns.response_object(asked.model, asked.metadata, tokens, store=store)
    span = trace.get_current_span().get_span_context()
    turn = await svc.store.begin(
        who.principal,
        response,
        input_items=[_user_message(question)],
        conversation_id=conversation,
        previous_id=asked.previous_response_id,
        title=title(question),
        links=svc.config.citations.links,
        config_hash=svc.config.config_hash,
        trace_id=format(span.trace_id, "032x") if span.is_valid else None,
        store=store,
    )
    if history:
        turn.messages = ModelMessagesTypeAdapter.dump_python(asked.history(), mode="json")
    runner = turns.Runner(
        config=svc.config,
        agent=agent,
        model=svc.models[agent.model],
        store=svc.store,
        turn=turn,
        question=question,
        principal=who.principal,
        token=who.token,
        response=response,
        instrumentation=svc.instrumentation,
        shortened=svc.shortened,
        keep=svc.keep,
    )
    if asked.stream:
        return StreamingResponse(
            _sse(svc, runner),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    async with aclosing(turns.events(runner, KEEPALIVE_S, svc.track)) as events:
        async for _ in events:
            if await request.is_disconnected():
                break
    return JSONResponse(clean(runner.response))


async def _sse(svc: Service, runner: turns.Runner) -> AsyncIterator[str]:
    async with aclosing(turns.events(runner, KEEPALIVE_S, svc.track)) as events:
        async for event in events:
            if event is None:
                yield ": keepalive\n\n"
            else:
                data = json.dumps(clean(event), ensure_ascii=False)
                yield f"event: {event['type']}\ndata: {data}\n\n"


def _user_message(text: str) -> dict[str, Any]:
    return {
        "id": new_id("msg"),
        "type": "message",
        "role": "user",
        "status": "completed",
        "content": [{"type": "input_text", "text": text}],
    }


def title(question: str) -> str:
    """The first question, shortened at a word, until the user renames the conversation."""
    line = " ".join(question.split())
    if len(line) <= TITLE_CHARS:
        return line
    return line[:TITLE_CHARS].rsplit(" ", 1)[0] + " …"


@router.get("/responses/{response_id}")
async def get_response(response_id: str, svc: ServiceDep, who: CallerDep) -> dict[str, Any]:
    return await svc.store.response(who.principal, response_id)


@router.delete("/responses/{response_id}")
async def delete_response(response_id: str, svc: ServiceDep, who: CallerDep) -> dict[str, Any]:
    await svc.store.delete_response(who.principal, response_id)
    return {"id": response_id, "object": "response", "deleted": True}


# conversations -------------------------------------------------------------------------

Limit = Annotated[int, Query(ge=1, le=100)]


@router.get("/conversations")
async def list_conversations(
    svc: ServiceDep, who: CallerDep, limit: Limit = 20, after: str | None = None
) -> dict[str, Any]:
    return await svc.store.conversations(who.principal, limit, after)


@router.post("/conversations")
async def create_conversation(request: Request, svc: ServiceDep, who: CallerDep) -> dict[str, Any]:
    asked = await read(request, ConversationRequest, optional=True)
    return await svc.store.create(who.principal, asked.metadata)


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, svc: ServiceDep, who: CallerDep) -> dict[str, Any]:
    return await svc.store.conversation(who.principal, conversation_id)


@router.post("/conversations/{conversation_id}")
async def update_conversation(
    conversation_id: str, request: Request, svc: ServiceDep, who: CallerDep
) -> dict[str, Any]:
    asked = await read(request, ConversationRequest)
    return await svc.store.update(who.principal, conversation_id, asked.metadata)


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str, svc: ServiceDep, who: CallerDep
) -> dict[str, Any]:
    await svc.store.delete(who.principal, conversation_id)
    return {"id": conversation_id, "object": "conversation.deleted", "deleted": True}


@router.get("/conversations/{conversation_id}/items")
async def list_items(
    conversation_id: str,
    svc: ServiceDep,
    who: CallerDep,
    limit: Limit = 20,
    after: str | None = None,
    order: Literal["asc", "desc"] = "desc",
) -> dict[str, Any]:
    return await svc.store.items(
        who.principal, conversation_id, limit=limit, after=after, order=order
    )
