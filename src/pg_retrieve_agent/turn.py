"""One turn: the loop of model and tool calls, as events of the Responses API (docs/spec.md
3.2 and 9).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, Coroutine
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace
from opentelemetry.metrics import Counter
from pydantic_ai import Agent, AgentRunResultEvent
from pydantic_ai.capabilities import Instrumentation
from pydantic_ai.exceptions import (
    AgentRunError,
    ModelAPIError,
    OutputTokenLimitExceeded,
    UsageLimitExceeded,
)
from pydantic_ai.messages import (
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits

from pg_retrieve_agent import prompt, tools
from pg_retrieve_agent.citations import Citer
from pg_retrieve_agent.config import AgentConfig, Config, read_secret
from pg_retrieve_agent.context import (
    AGENT,
    OWN_TOOLS,
    Access,
    ContextError,
    ContextModel,
    own_tools,
    read_again,
)
from pg_retrieve_agent.guard import Cutter, Guard
from pg_retrieve_agent.servers import ServerError, Servers
from pg_retrieve_agent.store import Store, Turn, new_id

log = logging.getLogger("pg_retrieve_agent.turn")

Event = dict[str, Any]


def response_object(
    model: str, metadata: dict[str, str], max_output_tokens: int, *, store: bool
) -> dict[str, Any]:
    return {
        "id": new_id("resp"),
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": metadata,
        "model": model,
        "output": [],
        "parallel_tool_calls": True,
        "temperature": None,
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "max_output_tokens": max_output_tokens,
        "previous_response_id": None,
        "conversation": None,
        "store": store,
        "usage": None,
    }


def error_code(exc: BaseException) -> tuple[str, str]:
    """What the client is told; the details go to the log."""
    if isinstance(exc, BaseExceptionGroup):
        return error_code(exc.exceptions[0])
    if isinstance(exc, ModelAPIError):
        return "server_error", "the model endpoint failed"
    if isinstance(exc, CoreError):
        return "server_error", "the document service failed"
    if isinstance(exc, ServerError):
        return "server_error", f"the source {exc} is not available"
    if isinstance(exc, ContextError):
        return "context_length_exceeded", "the conversation is too long for the model"
    return "server_error", "the turn failed"


class CoreError(RuntimeError):
    """The core's MCP server cannot be used."""


@dataclass
class Runner:
    """Runs one turn and puts its events on a queue; `None` marks the end."""

    config: Config
    agent: AgentConfig
    model: Model
    store: Store
    turn: Turn
    question: str
    principal: str
    token: str = field(repr=False)
    response: dict[str, Any]
    instrumentation: InstrumentationSettings
    shortened: Counter
    keep: Callable[[Coroutine[Any, Any, Any]], asyncio.Task[Any]]
    """Starts work that outlives the turn's own task, also at shutdown."""
    queue: asyncio.Queue[Event | None] = field(default_factory=asyncio.Queue)
    _servers: Servers = field(default_factory=Servers)
    _state: tools.TurnState | None = None
    _guard: Guard | None = None
    _sequence: int = 0
    _calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    _open: dict[int, _Open] = field(default_factory=dict)

    # events ------------------------------------------------------------------------

    def emit(self, kind: str, **values: Any) -> None:
        self.queue.put_nowait({"type": kind, "sequence_number": self._sequence, **values})
        self._sequence += 1

    def _snapshot(self) -> dict[str, Any]:
        return {**self.response, "output": list(self.response["output"])}

    def _add_item(self, item: dict[str, Any]) -> int:
        output: list[dict[str, Any]] = self.response["output"]
        output.append(item)
        self.emit(
            "response.output_item.added", output_index=len(output) - 1, item=json.loads(_dump(item))
        )
        return len(output) - 1

    # the turn ------------------------------------------------------------------------

    async def run(self) -> None:
        messages: list[ModelMessage] | None = None
        cancelled = False
        if self.config.guard is not None:
            self._guard = Guard(self.config.guard)
        self.emit("response.created", response=self._snapshot())
        self.emit("response.in_progress", response=self._snapshot())
        try:
            async with asyncio.timeout(self.config.limits.turn_seconds):
                messages = await self._loop()
        except TimeoutError:
            self._incomplete("max_duration")
        except asyncio.CancelledError:  # the client left, or the service stops
            cancelled = True
            self._incomplete("cancelled")
        except Exception as exc:
            if reason := self._limit(exc):
                self._incomplete(reason)
            else:
                code, message = error_code(exc)
                log.warning("turn failed", extra={"error": type(exc).__name__}, exc_info=exc)
                self.response["status"] = "failed"
                self.response["error"] = {"code": code, "message": message}
        else:
            if self.response["status"] == "in_progress":
                self.response["status"] = "completed"
        self._close_items()
        self._report_guard()
        self.response["completed_at"] = int(time.time())
        used = self.response["usage"]
        spent = used and self.keep(self.store.spend(self.principal, used["total_tokens"]))
        try:
            if self.response["store"] and not await self._stored(messages):
                self.response["store"] = False
                self.keep(self.store.release(self.response["id"]))
            if spent:  # before the client can ask again
                await asyncio.shield(spent)
        finally:
            self.emit(f"response.{self.response['status']}", response=self._snapshot())
            self.queue.put_nowait(None)
        if cancelled:
            raise asyncio.CancelledError

    async def _stored(self, messages: list[ModelMessage] | None) -> bool:
        try:
            saved = ModelMessagesTypeAdapter.dump_python(
                self._short_record() if messages is None else messages, mode="json"
            )
        except Exception:
            log.exception("turn cannot be stored")
            return False
        # a task of its own, which goes on when this one is cancelled
        work = self.keep(self.store.record(self.turn, self._snapshot(), saved))
        return bool(await asyncio.shield(work))

    def _limit(self, exc: BaseException) -> str | None:
        """The limit that an error stands for, if it does."""
        if isinstance(exc, BaseExceptionGroup):
            return self._limit(exc.exceptions[0])
        if isinstance(exc, OutputTokenLimitExceeded):  # while reasoning or in a tool call
            return "max_output_tokens"
        if isinstance(exc, UsageLimitExceeded):  # it asked for tools it no longer had
            return (self._state and self._state.limited) or "max_steps"
        return None

    def _incomplete(self, reason: str) -> None:
        self.response["status"] = "incomplete"
        self.response["incomplete_details"] = {"reason": reason}

    def _short_record(self) -> list[ModelMessage]:
        """A turn that did not end normally: the question and what the user has seen."""
        text = "\n\n".join(
            part["text"]
            for item in self.response["output"]
            if item["type"] == "message"
            for part in item["content"]
        )
        return [
            ModelRequest(parts=[UserPromptPart(self.question)]),
            ModelResponse(parts=[TextPart(text or "(This turn ended without an answer.)")]),
        ]

    async def _loop(self) -> list[ModelMessage]:
        limits = self.config.limits
        state = tools.TurnState(
            self.agent.collections, self.turn.book, limits.max_steps, limits.max_tool_calls
        )
        self._state = state
        usage = RunUsage()
        core = self.config.core
        client = tools.http_client(
            self.token, core.timeout_seconds, traced=True,
            agent_token=read_secret(core.agent_token_secret) if core.agent_token_secret else None,
        )  # fmt: skip
        history = ModelMessagesTypeAdapter.validate_python(self.turn.messages)
        self._learn(history)
        server = tools.core_server(self.config, client)
        async with client, _entered(tools.quiet_close(server)), AsyncExitStack() as stack:
            await self._servers.open(stack, self.config, self.agent.servers, self.token)
            collections = await self._collections(server)
            instructions = prompt.build(
                self.agent.prompt, collections, self._servers.items, self.config.guard
            )
            access = Access({c["name"] for c in collections}, set(self.agent.servers))
            model = ContextModel(
                self.model,
                self.config.context,
                self.config.models.chat[self.agent.model].context_tokens,
                self.response["max_output_tokens"],
                access,
                access.closed(self.turn.book.items),  # of earlier turns; new ones are checked
            )
            agent = Agent(
                model,
                deps_type=tools.TurnState,
                name=self.response["model"],
                instructions=instructions,
                toolsets=[
                    tools.core_tools(server),
                    *self._servers.toolsets(),
                    *own_tools(self.config.context),
                ],
                capabilities=[Instrumentation(self.instrumentation)],
                # wrong names and arguments; the steps of the turn are the limit
                retries={"tools": limits.max_steps + 2, "output": 1},
            )
            result = None
            try:
                async with agent.run_stream_events(
                    self.question,
                    deps=state,
                    message_history=history,
                    model_settings=ModelSettings(max_tokens=self.response["max_output_tokens"]),
                    # the tools are withheld before this; it only stops a model that ignores that
                    usage_limits=UsageLimits(request_limit=limits.max_steps + 2),
                    usage=usage,
                    conversation_id=self.turn.conversation_id,
                ) as events:
                    async for event in events:
                        if isinstance(event, AgentRunResultEvent):
                            result = event.result
                        else:
                            self._on_event(event, state)
            finally:
                self.response["usage"] = _usage(usage)
                self._report_context(model)
        if result is None:
            raise AgentRunError("the run ended without a result")
        messages = result.new_messages()
        if model.view is not None:
            everything = result.all_messages()
            again = read_again(everything, len(everything) - len(messages), model.view)
            self.response["pg_retrieve"]["context"]["read_again"] = again
        last = messages[-1]
        if isinstance(last, ModelResponse) and last.finish_reason == "length":
            self._incomplete("max_output_tokens")
        elif state.limited:
            self._incomplete(state.limited)
        return messages

    def _report_context(self, model: ContextModel) -> None:
        """What the last model request of the turn did not show, for the client and the trace."""
        if model.view is None:
            return
        report = model.view.report()
        self.response["pg_retrieve"] = {"context": report}
        span = trace.get_current_span()
        for name in ("shortened", "too_long", "no_access", "dropped_turns"):
            if report[name]:
                span.add_event(f"context.{name}", {"pg_retrieve_agent.count": report[name]})

    def _learn(self, messages: list[ModelMessage]) -> None:
        """The restricted text that earlier turns were shown."""
        for message in messages:
            for part in message.parts if isinstance(message, ModelRequest) else ():
                if isinstance(part, ToolReturnPart):
                    self._learn_result(part.content)

    def _learn_result(self, content: Any) -> None:
        if self._guard is None:
            return
        rights = None
        if isinstance(content, dict) and "result" in content:  # of a further server
            handle = str(content.get("handle", "")).removeprefix("s")
            known = self.turn.book.items.get(int(handle)) if handle.isdecimal() else None
            rights = (known or {}).get("rights")
        self._guard.learn(content, rights)

    def _report_guard(self) -> None:
        if self._guard is None:
            return
        report = self._guard.report()
        self.response["pg_retrieve"] = {**self.response.get("pg_retrieve", {}), "guard": report}
        if count := report["shortened"]:
            self.shortened.add(count)
            trace.get_current_span().add_event("guard.redacted", {"pg_retrieve_agent.count": count})

    async def _collections(self, server: Any) -> list[dict[str, Any]]:
        args = tools.scoped({}, self.agent.collections)
        try:
            found = tools.as_object(await server.direct_call_tool("list_collections", args))
        except Exception as exc:
            raise CoreError(str(exc)) from exc
        return list(found.get("collections", []))

    # model and tool events -------------------------------------------------------------

    def _on_event(self, event: Any, state: tools.TurnState) -> None:
        match event:
            case PartStartEvent(index=index, part=TextPart(content=text)):
                self._open[index] = self._start_text()
                self._text(index, text)
            case PartDeltaEvent(index=index, delta=TextPartDelta(content_delta=text)):
                self._text(index, text)
            case PartEndEvent(index=index, part=TextPart()):
                self._end_text(index)
            case PartStartEvent(index=index, part=ThinkingPart(content=text)):
                if self.agent.show_reasoning:
                    self._open[index] = self._start_reasoning()
                    self._reasoning(index, text)
            case PartDeltaEvent(index=index, delta=ThinkingPartDelta(content_delta=text)):
                self._reasoning(index, text or "")
            case PartEndEvent(index=index, part=ThinkingPart()):
                self._end_reasoning(index)
            case FunctionToolCallEvent(part=part):
                self._tool_call(part.tool_name, part.args_as_json_str(), part.tool_call_id)
            case FunctionToolResultEvent(part=part):
                self._tool_result(part, state)

    def _start_text(self) -> _Open:
        item: dict[str, Any] = {
            "id": new_id("msg"),
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        }
        at = self._add_item(item)
        part: dict[str, Any] = {"type": "output_text", "text": "", "annotations": []}
        item["content"] = [part]
        self.emit(
            "response.content_part.added",
            item_id=item["id"], output_index=at, content_index=0, part=json.loads(_dump(part)),
        )  # fmt: skip
        return _Open(item, at, Citer(self.turn.book), self._cutter())

    def _cutter(self) -> Cutter | None:
        return self._guard.cutter() if self._guard else None

    def _text(self, index: int, delta: str, *, final: bool = False) -> None:
        opened = self._open.get(index)
        if opened is None or opened.citer is None:
            return
        where = {"item_id": opened.item["id"], "output_index": opened.at, "content_index": 0}
        if opened.cutter:
            delta = opened.cutter.feed(delta, final=final)
        before = len(opened.citer.annotations)
        text, added = opened.citer.feed(delta, final=final)
        for note in added:
            details = note["pg_retrieve"]
            if self._guard and "arguments" in details:  # written by the model as well
                details["arguments"] = self._guard.values(details["arguments"])
        part = opened.item["content"][0]
        part["text"], part["annotations"] = opened.citer.text, opened.citer.annotations
        if text:
            self.emit("response.output_text.delta", **where, delta=text, logprobs=[])
        for n, note in enumerate(added, before):
            self.emit(
                "response.output_text.annotation.added",
                **where, annotation_index=n, annotation=note,
            )  # fmt: skip

    def _end_text(self, index: int, status: str = "completed") -> None:
        self._text(index, "", final=True)
        opened = self._open.pop(index, None)
        if opened is None or opened.citer is None:
            return
        if opened.citer.unknown:
            trace.get_current_span().add_event(
                "citation.unknown", {"pg_retrieve_agent.count": opened.citer.unknown}
            )
        item, part = opened.item, opened.item["content"][0]
        item["status"] = status
        where = {"item_id": item["id"], "output_index": opened.at, "content_index": 0}
        self.emit("response.output_text.done", **where, text=part["text"], logprobs=[])
        self.emit("response.content_part.done", **where, part=part)
        self.emit("response.output_item.done", output_index=opened.at, item=item)

    def _start_reasoning(self) -> _Open:
        item = {
            "id": new_id("rs"),
            "type": "reasoning",
            "status": "in_progress",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": ""}],
        }
        return _Open(item, self._add_item(item), None, self._cutter())

    def _reasoning(self, index: int, delta: str, *, final: bool = False) -> None:
        opened = self._open.get(index)
        if opened is None or opened.citer is not None:
            return
        if opened.cutter:
            delta = opened.cutter.feed(delta, final=final)
        if not delta:
            return
        opened.item["content"][0]["text"] += delta
        self.emit(
            "response.reasoning_text.delta",
            item_id=opened.item["id"], output_index=opened.at, content_index=0, delta=delta,
        )  # fmt: skip

    def _end_reasoning(self, index: int, status: str = "completed") -> None:
        self._reasoning(index, "", final=True)
        opened = self._open.pop(index, None)
        if opened is None:
            return
        opened.item["status"] = status
        self.emit(
            "response.reasoning_text.done",
            item_id=opened.item["id"], output_index=opened.at, content_index=0,
            text=opened.item["content"][0]["text"],
        )  # fmt: skip
        self.emit("response.output_item.done", output_index=opened.at, item=opened.item)

    def _tool_call(self, name: str, arguments: str, call_id: str) -> None:
        server, name = self._servers.of(name) or (
            AGENT if name in OWN_TOOLS else tools.CORE,
            name,
        )
        item = {
            "id": new_id("mcp"),
            "type": "mcp_call",
            "server_label": server,
            "name": name,
            "arguments": "",  # they follow in an event of their own (3.2)
            "status": "in_progress",
            "output": None,
            "error": None,
            "approval_request_id": None,
        }
        at = self._add_item(item)
        if self._guard:
            arguments = self._guard.arguments(arguments)
        item["arguments"] = arguments
        self._calls[call_id] = {"item": item, "at": at}
        where = {"item_id": item["id"], "output_index": at}
        self.emit("response.mcp_call_arguments.done", **where, arguments=arguments)
        self.emit("response.mcp_call.in_progress", **where)

    def _tool_result(self, part: Any, state: tools.TurnState) -> None:
        call = self._calls.pop(part.tool_call_id, None)
        if call is None:
            return
        item, at = call["item"], call["at"]
        good = isinstance(part, ToolReturnPart) and part.outcome == "success"
        if good:
            raw = state.raw.pop(part.tool_call_id, part.content)
            if self._guard:
                self._learn_result(part.content)
                raw = self._limited(item["server_label"], raw)
            item["output"] = raw if isinstance(raw, str) else _dump(raw)
        else:
            message = str(part.content)  # can repeat the arguments
            message = self._guard.values(message) if self._guard else message
            item["error"] = {"type": "mcp_tool_execution_error", "content": message}
        item["status"] = "completed" if good else "failed"
        self.emit(f"response.mcp_call.{item['status']}", item_id=item["id"], output_index=at)
        self.emit("response.output_item.done", output_index=at, item=item)

    def _limited(self, server: str, raw: Any) -> Any:
        """A tool result as far as the client may see it."""
        if self._guard is None or server == AGENT:
            return raw
        if server == tools.CORE:
            return self._guard.output(raw)
        return self._guard.other_output(raw, self.config.servers[server].rights)

    def _close_items(self) -> None:
        """Items left open by a turn that ended early."""
        for index, opened in list(self._open.items()):
            if opened.citer is not None:
                self._end_text(index, "incomplete")
            else:
                self._end_reasoning(index, "incomplete")
        for call in self._calls.values():
            call["item"]["status"] = "incomplete"
            self.emit("response.output_item.done", output_index=call["at"], item=call["item"])
        self._calls.clear()


@dataclass
class _Open:
    """An output item that is still being written."""

    item: dict[str, Any]
    at: int
    citer: Citer | None
    cutter: Cutter | None  # None: no output guard


class _entered:  # noqa: N801
    """Opens the connection to the core, telling its failure from one during the turn."""

    def __init__(self, server: Any) -> None:
        self.server = server

    async def __aenter__(self) -> None:
        try:
            await self.server.__aenter__()
        except Exception as exc:
            raise CoreError(str(exc)) from exc

    async def __aexit__(self, *exc: Any) -> None:
        await self.server.__aexit__(*exc)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _usage(usage: RunUsage) -> dict[str, Any]:
    return {
        "input_tokens": usage.input_tokens,
        "input_tokens_details": {
            "cached_tokens": usage.cache_read_tokens,
            "cache_write_tokens": usage.cache_write_tokens,
        },
        "output_tokens": usage.output_tokens,
        "output_tokens_details": {"reasoning_tokens": usage.details.get("reasoning_tokens", 0)},
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }


async def events(
    runner: Runner, keepalive: float, started: Callable[[asyncio.Task[None]], None]
) -> AsyncGenerator[Event | None]:
    """The events of a running turn; `None` when nothing came for `keepalive` seconds.

    Leaving the iterator early cancels the turn, which then records what it has.
    """
    task = asyncio.create_task(runner.run())
    # it ends the queue itself; this is for an error in doing so, or the client would wait
    task.add_done_callback(lambda _: runner.queue.put_nowait(None))
    started(task)
    try:
        while True:
            try:
                event = await asyncio.wait_for(runner.queue.get(), keepalive)
            except TimeoutError:
                yield None
                continue
            if event is None:
                return
            yield event
    finally:
        task.cancel()
