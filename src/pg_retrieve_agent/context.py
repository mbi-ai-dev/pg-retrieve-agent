"""What the model sees of a conversation (docs/spec.md 7.2).

The run keeps the full record; `ContextModel` shortens a copy of it just before each model
request. Nothing here is written by a model, and the same record always gives the same view.
"""

from __future__ import annotations

import json
import math
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

from pg_retrieve_agent.config import ContextConfig
from pg_retrieve_agent.tools import TurnState, limit_reached

AGENT = "agent"
"""The `server_label` of the agent's own tools."""
OWN_TOOLS = ("pin", "unpin")

LISTS = ("hits", "documents", "parts")
KEPT = (
    "handle", "collection", "doc_id", "title", "chunk_id", "pages", "lines", "heading_path",
)  # fmt: skip
"""What a stub keeps: enough to cite the source and to read it again."""
SMALL = 200
"""Results up to this many characters stay as they are."""
OVERHEAD = 20
"""Characters counted for the frame of each part of a message."""

SHORTENED = "shortened; read it again if you need the text"
TOO_LONG = "too long to show; read a smaller part"
NO_ACCESS = "not available: this user or this agent cannot read it now"
DROPPED = "(Earlier turns of this conversation are no longer shown.)"
_NOTE = UserPromptPart(DROPPED)

Place = tuple[int, int]  # message, part


class ContextError(RuntimeError):
    """The turn does not fit into the model's context."""


@dataclass
class View:
    """The messages of one model request, and what was left out of them."""

    messages: list[ModelMessage]
    shortened: set[Place] = field(default_factory=set)
    too_long: set[Place] = field(default_factory=set)
    no_access: int = 0
    dropped_turns: int = 0
    pinned: list[str] = field(default_factory=list)

    def report(self) -> dict[str, Any]:
        return {
            "shortened": len(self.shortened),
            "too_long": len(self.too_long),
            "no_access": self.no_access,
            "dropped_turns": self.dropped_turns,
            "pinned": self.pinned,
        }


@dataclass(frozen=True)
class Access:
    """Which stored sources this turn may show (docs/spec.md 7.2)."""

    collections: AbstractSet[str]  # that this user can read now, through this agent
    servers: AbstractSet[str]

    def closed(self, items: Mapping[int, Mapping[str, Any]]) -> set[str]:
        """The handles of the sources that stay hidden."""
        return {
            f"s{handle}"
            for handle, data in items.items()
            if (
                data.get("collection") not in self.collections
                if data["server"] == "core"
                else data["server"] not in self.servers
            )
        }

    def hide(
        self, messages: Sequence[ModelMessage], closed: AbstractSet[str]
    ) -> tuple[list[ModelMessage], int]:
        """A copy without what is closed, and the number of results it changed."""
        out: list[ModelMessage] = []
        count = 0
        for message in messages:
            if isinstance(message, ModelRequest):
                parts = [
                    replace(p, content=self._open(p.content, closed))
                    if isinstance(p, ToolReturnPart)
                    else p
                    for p in message.parts
                ]
                count += sum(a != b for a, b in zip(parts, message.parts, strict=True))
                out.append(replace(message, parts=parts))
            else:
                out.append(message)
        if count:  # reasoning may quote what it was about
            out = [_without_reasoning(m) if isinstance(m, ModelResponse) else m for m in out]
        return out, count

    def _open(self, content: Any, closed: AbstractSet[str]) -> Any:
        if not isinstance(content, dict):
            return content
        if content.get("handle") in closed:
            return {**_kept(content), "note": NO_ACCESS}
        out = dict(content)
        for name in LISTS:
            if isinstance(entries := content.get(name), list):
                out[name] = [
                    {**_kept(e), "note": NO_ACCESS}
                    if isinstance(e, dict) and e.get("handle") in closed
                    else e
                    for e in entries
                ]
        if "handle" not in content and isinstance(found := content.get("collections"), list):
            out["collections"] = [
                c for c in found if not isinstance(c, dict) or c.get("name") in self.collections
            ]
        return out


def _without_reasoning(message: ModelResponse) -> ModelResponse:
    parts = [p for p in message.parts if not isinstance(p, ThinkingPart)]
    return replace(message, parts=parts or [TextPart("(no answer)")])


def fit(messages: Sequence[ModelMessage], full_turns: int, budget: int | None) -> View:
    """Shorten the results of older turns, and more when `budget` (characters) needs it."""
    pins = pinned(messages)
    keep = _places(messages, pins)
    view = View(list(messages), pinned=pins)
    starts = [i for i, m in enumerate(messages) if _asks(m)] or [0]
    results = [
        (i, j)
        for i, m in enumerate(messages)
        if isinstance(m, ModelRequest)
        for j, p in enumerate(m.parts)
        if isinstance(p, ToolReturnPart)
    ]

    def shorten(place: Place, note: str = SHORTENED) -> int:
        """The characters it saved."""
        i, j = place
        part = view.messages[i].parts[j]
        assert isinstance(part, ToolReturnPart)
        short = replace(part, content=_stub(part.content, keep.get(place, set()), note))
        saved = _part_size(part) - _part_size(short)
        if saved <= 0:
            return 0
        parts = [*view.messages[i].parts]
        parts[j] = short
        view.messages[i] = replace(view.messages[i], parts=parts)  # type: ignore[arg-type]
        (view.shortened if note is SHORTENED else view.too_long).add(place)
        return saved

    recent = starts[-full_turns] if len(starts) >= full_turns else 0
    for place in results:
        if place[0] < recent:
            shorten(place)
    if budget is None:
        return view

    size = sum(_size(m) for m in view.messages)
    for place in results:  # one result must not push out everything else
        if size > budget and _part_size(view.messages[place[0]].parts[place[1]]) > budget / 2:
            size -= shorten(place, TOO_LONG)
    newest = len(messages) - 1
    for place in results:
        if size > budget and place[0] < newest and place not in view.shortened | view.too_long:
            size -= shorten(place)
    if size > budget:
        gone, size = _oldest(view.messages, starts, {i for i, _ in keep}, size, budget)
        for place in results:  # what was just read goes last
            if size > budget and place[0] == newest and place not in view.too_long:
                size -= shorten(place, TOO_LONG)
        _leave_out(view, gone)
    if size > budget:
        raise ContextError
    return view


def _oldest(
    messages: list[ModelMessage], starts: list[int], pinned_in: set[int], size: int, budget: int
) -> tuple[list[range], int]:
    """The turns to leave out, and the size without them.

    Never the current turn, nor one with a pinned source.
    """
    gone: list[range] = []
    for start, end in pairwise(starts):
        if size <= budget:
            break
        turn = range(start, end)
        if pinned_in.isdisjoint(turn):
            if not gone:
                size += _part_size(_NOTE)
            size -= sum(_size(messages[i]) for i in turn)
            gone.append(turn)
    return gone, size


def _leave_out(view: View, turns: list[range]) -> None:
    if not turns:
        return
    gone = {i for turn in turns for i in turn}
    view.dropped_turns = len(turns)
    view.messages = [m for i, m in enumerate(view.messages) if i not in gone]
    first = view.messages[0]
    assert isinstance(first, ModelRequest)
    view.messages[0] = replace(first, parts=[_NOTE, *first.parts])
    view.shortened = {p for p in view.shortened if p[0] not in gone}
    view.too_long = {p for p in view.too_long if p[0] not in gone}


def _asks(message: ModelMessage) -> bool:
    """Whether a turn begins here.

    With tool results in the same message, it is a note of the library, such as that the
    tools are withdrawn, and not a question.
    """
    kinds = {type(p) for p in message.parts} if isinstance(message, ModelRequest) else set()
    return UserPromptPart in kinds and kinds.isdisjoint({ToolReturnPart, RetryPromptPart})


# sources in tool results --------------------------------------------------------------


def _entries(content: Any) -> Iterator[dict[str, Any]]:
    """The sources in a tool result; each has a handle."""
    if not isinstance(content, dict):
        return
    if "handle" in content:
        yield content
    for name in LISTS:
        for entry in content.get(name) or ():
            if isinstance(entry, dict) and "handle" in entry:
                yield entry


def _stub(content: Any, keep: set[str], note: str) -> Any:
    if len(_dump(content)) <= SMALL:
        return content
    entries = list(_entries(content))
    if not entries:
        return {"note": note}
    if entries[0] is content:
        return content if content["handle"] in keep else {**_kept(content), "note": note}
    out: dict[str, Any] = {
        name: [e if e["handle"] in keep else _kept(e) for e in content[name] if "handle" in e]
        for name in LISTS
        if name in content
    }
    return {**_kept(content), **out, "note": note}


def _kept(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: entry[k] for k in KEPT if entry.get(k) not in (None, "", [])}


def sources(messages: Sequence[ModelMessage]) -> Iterator[tuple[Place, dict[str, Any]]]:
    for i, message in enumerate(messages):
        for j, part in enumerate(message.parts if isinstance(message, ModelRequest) else ()):
            if isinstance(part, ToolReturnPart) and part.tool_name not in OWN_TOOLS:
                for entry in _entries(part.content):
                    yield (i, j), entry


def _latest(messages: Sequence[ModelMessage]) -> dict[str, tuple[Place, dict[str, Any]]]:
    """Per handle the last result that has its text, or else the last that names it."""
    out: dict[str, tuple[Place, dict[str, Any]]] = {}
    for place, entry in sources(messages):
        before = out.get(entry["handle"])
        if before is None or _has_text(entry) or not _has_text(before[1]):
            out[entry["handle"]] = (place, entry)
    return out


def _has_text(entry: dict[str, Any]) -> bool:
    return "text" in entry or "result" in entry


def _places(messages: Sequence[ModelMessage], pins: Sequence[str]) -> dict[Place, set[str]]:
    out: dict[Place, set[str]] = {}
    latest = _latest(messages) if pins else {}
    for handle in pins:
        if handle in latest:
            out.setdefault(latest[handle][0], set()).add(handle)
    return out


def read_again(messages: Sequence[ModelMessage], before: int, view: View) -> int:
    """Sources read since message `before` that the view had shortened."""
    short = {
        e["handle"]
        for place, e in sources(messages[:before])
        if place in view.shortened and e["handle"] not in view.pinned
    }
    new = {e["handle"] for _, e in sources(messages[before:]) if _has_text(e)}
    return len(short & new)


# pinning ------------------------------------------------------------------------------


def pinned(messages: Sequence[ModelMessage]) -> list[str]:
    """The pinned handles: the calls of `pin` and `unpin` that succeeded, replayed."""
    out: list[str] = []
    for message in messages:
        for part in message.parts if isinstance(message, ModelRequest) else ():
            if not isinstance(part, ToolReturnPart) or part.outcome != "success":
                continue
            content: Any = part.content
            if part.tool_name == "pin" and content["pinned"] not in out:
                out.append(content["pinned"])
            elif part.tool_name == "unpin" and content["unpinned"] in out:
                out.remove(content["unpinned"])
    return out


def _pins(ctx: RunContext[TurnState]) -> list[str]:
    """The pins as of now. Calls of one step do not see each other in the messages."""
    if ctx.deps.pins is None:
        ctx.deps.pins = pinned(ctx.messages)
    return ctx.deps.pins


def own_tools(config: ContextConfig) -> list[AbstractToolset[TurnState]]:
    if not config.pinned_tokens:
        return []
    tools: FunctionToolset[TurnState] = FunctionToolset()

    @tools.tool
    async def pin(ctx: RunContext[TurnState], handle: str) -> dict[str, str]:
        """Keep a source in full for the rest of the conversation.

        For the few passages that later questions will need again. Results that are not
        pinned are shortened after a while.

        Args:
            handle: The handle of a source you have read, such as s3.
        """
        ctx.deps.count()
        handle = handle.strip("[] ")
        latest = _latest(ctx.messages)
        if handle not in latest:
            raise ToolFailed("not_found: no source with this handle")
        pins = _pins(ctx)
        size = sum(len(_dump(latest[h][1])) for h in {handle, *pins} & {*latest})
        if size > config.pinned_tokens * config.chars_per_token:
            raise ToolFailed("refused: the pinned sources are too long together; unpin one first")
        if handle not in pins:
            pins.append(handle)
        return {"pinned": handle}

    @tools.tool
    async def unpin(ctx: RunContext[TurnState], handle: str) -> dict[str, str]:
        """Release a pinned source.

        Args:
            handle: The handle of the source, such as s3.
        """
        ctx.deps.count()
        handle = handle.strip("[] ")
        pins = _pins(ctx)
        if handle not in pins:
            raise ToolFailed("not_found: this source is not pinned")
        pins.remove(handle)
        return {"unpinned": handle}

    async def offer(ctx: RunContext[TurnState], offered: list[Any]) -> list[Any]:
        return [] if limit_reached(ctx) else offered

    return [tools.prepared(offer)]


# size ----------------------------------------------------------------------------------


def _dump(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _part_size(part: Any) -> int:
    match part:
        case ToolCallPart():
            return OVERHEAD + len(part.tool_name) + len(part.args_as_json_str())
        case TextPart() | ThinkingPart() | UserPromptPart() | ToolReturnPart():
            return OVERHEAD + len(_dump(part.content))
        case _:
            return OVERHEAD + len(_dump(getattr(part, "content", "")))


def _size(message: ModelMessage) -> int:
    return sum(_part_size(p) for p in message.parts)


def _fixed_size(parameters: ModelRequestParameters) -> int:
    """The instructions and the tools, which are sent with every request."""
    return sum(len(p.content) for p in parameters.instruction_parts or ()) + sum(
        OVERHEAD + len(t.name) + len(t.description or "") + len(_dump(t.parameters_json_schema))
        for t in parameters.function_tools
    )


# the model ------------------------------------------------------------------------------


class ContextModel(WrapperModel):
    """A model that is sent the view instead of the record."""

    def __init__(
        self,
        wrapped: Model,
        config: ContextConfig,
        context_tokens: int | None,
        output_tokens: int,
        access: Access,
        closed: AbstractSet[str],
    ) -> None:
        super().__init__(wrapped)
        self.config = config
        self.room = None if context_tokens is None else context_tokens - output_tokens
        self.access = access
        self.closed = closed
        self.view: View | None = None  # of the last request

    def _fit(self, messages: list[ModelMessage], params: ModelRequestParameters) -> View:
        budget = None
        if self.room is not None:
            budget = math.floor(self.room * self.config.chars_per_token) - _fixed_size(params)
        shown, hidden = self.access.hide(messages, self.closed)
        self.view = fit(shown, self.config.full_turns, budget)
        self.view.no_access = hidden
        return self.view

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        view = self._fit(messages, model_request_parameters)
        return await super().request(view.messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        view = self._fit(messages, model_request_parameters)
        async with super().request_stream(
            view.messages, model_settings, model_request_parameters, run_context
        ) as stream:
            yield stream
