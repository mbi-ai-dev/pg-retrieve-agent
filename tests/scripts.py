"""Scripted models: what they answer depends only on the messages they are given."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from pydantic_ai.exceptions import OutputTokenLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall


def returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    """The tool results since the last question."""
    out: list[ToolReturnPart] = []
    for message in messages:
        if isinstance(message, ModelRequest):
            new = [p for p in message.parts if isinstance(p, ToolReturnPart)]
            if not new and any(isinstance(p, UserPromptPart) for p in message.parts):
                out = []  # with results it is a note that the tools are withdrawn
            out += new
    return out


def call(at: int, tool: str, /, **args: Any) -> dict[int, DeltaToolCall]:
    call_id = f"call-{tool}-{at}"
    return {at: DeltaToolCall(name=tool, json_args=json.dumps(args), tool_call_id=call_id)}


async def researcher(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Searches, reads the hit, and answers with a real and an invented citation."""
    done = returns(messages)
    if not done:
        yield call(0, "search", lex=["mass"], vec=["mass of the Alpha widget"])
    elif len(done) == 1:
        yield call(0, "get_chunk", chunk_id="c-alpha")
        yield call(1, "get_chunk", chunk_id="c-missing")
    else:
        for piece in ("The mass is ", "12.4 kg [", "s1", "][s77].", " Done."):
            yield piece


async def browser(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Lists and reads without a search; cites what it read (s2, after the listed s1)."""
    done = returns(messages)
    if not done:
        yield call(0, "list_documents")
    elif len(done) == 1:
        yield call(0, "get_document", doc_id="alpha")
    else:
        yield "It is 12.4 kg [s2]."


async def plain(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Says how many messages it was given."""
    yield f"{len(messages)} messages"


async def never_done(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Searches as long as it has the tool."""
    if any(t.name == "search" for t in info.function_tools):
        yield call(0, "search", lex=[f"try {len(messages)}"])
    else:
        yield "This is what I found [s1]."


async def slow(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    yield "Beginning. "
    await asyncio.sleep(30)
    yield "Never sent."


async def broken(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    yield "Half an "
    raise RuntimeError("secret detail")


async def prober(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Tries to leave the collections of its agent."""
    if not returns(messages):
        yield call(0, "search", lex=["x"], collections=["private/*"])
        yield call(1, "get_chunk", chunk_id="c-secret")
    else:
        yield "Nothing. Tools: " + ", ".join(sorted(t.name for t in info.function_tools))


async def long_reader(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Reads the long document and cites what says something about the Gamma widget."""
    done = returns(messages)
    if not done:
        yield call(0, "get_document", doc_id="long")
    else:
        content: Any = done[0].content
        for part in content.get("parts", [content]):
            if "Gamma" in part["text"]:
                yield f"It is 17.9 kg [{part['handle']}]."


async def echo(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Repeats what it was shown."""
    yield " | ".join(
        f"{message.kind}: {part.content}"
        for message in messages
        for part in message.parts
        if isinstance(part, UserPromptPart | TextPart)
    )


async def dirty(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Reads, and answers with characters that cannot be stored."""
    if not returns(messages):
        yield call(0, "get_chunk", chunk_id="c-alpha")
    else:
        yield "a\x00b\ud800c [s1]"


async def clumsy(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Names a tool wrongly three times, sends bad arguments, and then answers."""
    step = sum(message.kind == "response" for message in messages)
    if step < 3:
        yield call(step, "look", x=step)
    elif step == 3:
        yield call(0, "search", lex=["x"], fields=[{"name": "year"}])
        yield call(1, "search", lex=["x"], fields="year")
    else:
        yield "Done."


async def stubborn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Asks for a tool even when it has none."""
    yield call(0, "search", lex=[f"try {len(messages)}"])


async def cut_off(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Reaches the token limit in a tool call, as pydantic-ai reports it."""
    yield "I look. "
    raise OutputTokenLimitExceeded("the limit was reached")


async def searches(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Searches once and answers, whatever came back."""
    if not returns(messages):
        yield call(0, "search", lex=["mass"])
    else:
        yield "Done."


async def eager(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Asks for eight searches at once."""
    if not returns(messages):
        for at in range(8):
            yield call(at, "search", lex=[f"try {at}"])
    else:
        yield "Done."


async def pins_all(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Reads two passages and pins both in one step."""
    done = returns(messages)
    if not done:
        yield call(0, "get_chunk", chunk_id="c-alpha")
        yield call(1, "get_chunk", chunk_id="c-beta")
    elif len(done) == 2:
        yield call(0, "pin", handle="s1")
        yield call(1, "pin", handle="s2")
    else:
        yield "Done."
