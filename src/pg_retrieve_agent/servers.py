"""Further MCP servers as sources next to the core (docs/spec.md 5).

A server gets a token of its own or, when configured and internal, the caller's. The
model sees only the allow-listed tools, under the server's prefix. What it writes into the
arguments of an external server leaves the site, so those are checked.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Iterable, Iterator
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset

from pg_retrieve_agent.citations import link
from pg_retrieve_agent.config import Config, ExternalConfig, McpServerConfig, read_secret
from pg_retrieve_agent.tools import (
    CONNECT_S,
    CallTool,
    TurnState,
    attempt,
    http_client,
    limit_reached,
    mcp_toolset,
    quiet_close,
)

log = logging.getLogger("pg_retrieve_agent.servers")

TITLE_CHARS = 120


class ServerError(RuntimeError):
    """A server that the agent cannot do without is not available."""


@dataclass
class Server:
    """One configured server during a turn."""

    name: str
    prefix: str
    spec: McpServerConfig
    external: ExternalConfig
    outside: frozenset[str]  # prefixes of external servers: their results may go out again
    tools: AbstractToolset[TurnState] | None = None  # None: not available
    instructions: str = ""

    async def process(
        self, ctx: RunContext[TurnState], call: CallTool, name: str, args: dict[str, Any]
    ) -> Any:
        """One tool call: arguments checked, result cut to size and given a handle."""
        ctx.deps.count()
        if name not in self.spec.tools:  # never offered, but a model can make up names
            raise ToolFailed("not_found: there is no such tool")
        if self.spec.scope == "external":
            check_arguments(args, self._inside(ctx.messages), self.external)
        result = plain(await attempt(call, name, args))
        url = None
        if self.spec.link:
            known = {**(result if isinstance(result, dict) else {}), **args}
            url = link([self.spec.link], known)
        text = result if isinstance(result, str) else dump(result)
        cut = len(text) > self.spec.max_result_chars
        if cut:
            result = text[: self.spec.max_result_chars]
        if ctx.tool_call_id:
            ctx.deps.raw[ctx.tool_call_id] = result
        shown = ", ".join(str(v) for v in args.values() if isinstance(v, str | int | float))
        found = {
            "server": self.name,
            "tool": name,
            "arguments": args,
            "title": f"{self.name}: {name} {shown}".strip()[:TITLE_CHARS],
            "rights": self.spec.rights,
        }
        key = f"tool\n{self.name}\n{name}\n{dump(args)}"
        out: dict[str, Any] = {"handle": ctx.deps.book.add_other(key, found, url), "result": result}
        if cut:
            out["note"] = f"cut after {self.spec.max_result_chars} of {len(text)} characters"
        return out

    def _inside(self, messages: Iterable[ModelMessage]) -> Iterator[str]:
        """The tool results of this conversation that did not come from outside."""
        for message in messages:
            for part in message.parts if isinstance(message, ModelRequest) else ():
                if not isinstance(part, ToolReturnPart):
                    continue
                if part.tool_name.partition("_")[0] in self.outside:
                    continue
                content: Any = part.content
                yield "\n".join(strings(content))
                if isinstance(content, dict) and "parts" in content:
                    # one passage over several pages, without what stands between them
                    yield "\n".join(p["text"] for p in content["parts"])

    async def offer(
        self, ctx: RunContext[TurnState], tools: list[ToolDefinition]
    ) -> list[ToolDefinition]:
        return [] if limit_reached(ctx) else [t for t in tools if t.name in self.spec.tools]


@dataclass
class Servers:
    """The servers of one agent, opened for one turn."""

    items: list[Server] = field(default_factory=list)

    def toolsets(self) -> list[AbstractToolset[TurnState]]:
        return [s.tools for s in self.items if s.tools is not None]

    def of(self, tool_name: str) -> tuple[str, str] | None:
        """The server and its own name of a tool the model called."""
        prefix, _, name = tool_name.partition("_")
        return next(((s.name, name) for s in self.items if s.prefix == prefix), None)

    async def open(
        self, stack: AsyncExitStack[Any], config: Config, names: Iterable[str], token: str
    ) -> None:
        """Connect to each server. One that does not answer is left out, unless required."""
        outside = frozenset(
            config.prefix(n) for n, s in config.servers.items() if s.scope == "external"
        )
        self.items = [
            Server(n, config.prefix(n), config.servers[n], config.external, outside) for n in names
        ]
        # each has its own stack within `stack`, so all are closed, however far they came
        stacks = [await stack.enter_async_context(AsyncExitStack[Any]()) for _ in self.items]
        opening = (self._open(s, own, token) for s, own in zip(self.items, stacks, strict=True))
        for failed in await asyncio.gather(*opening, return_exceptions=True):
            if isinstance(failed, BaseException):
                raise failed

    async def _open(self, server: Server, stack: AsyncExitStack[Any], token: str) -> None:
        name, spec = server.name, server.spec
        try:
            async with asyncio.timeout(CONNECT_S):
                toolset = await self._connect(stack, server, token)
                offered = {t.name for t in await toolset.list_tools()}
        except Exception as exc:
            await stack.aclose()
            if spec.required:
                raise ServerError(name) from exc
            log.warning("server not available", extra={"server": name, "error": type(exc).__name__})
            return
        if missing := sorted(set(spec.tools) - offered):
            log.warning("tools not found", extra={"server": name, "tools": missing})
        if spec.use_instructions:
            server.instructions = toolset.instructions or ""
        server.tools = toolset.prepared(server.offer).prefixed(server.prefix)

    async def _connect(
        self, stack: AsyncExitStack[Any], server: Server, token: str
    ) -> MCPToolset[TurnState]:
        spec = server.spec
        if spec.auth == "secret":
            assert spec.token_secret is not None  # checked by the configuration
            own: str | None = read_secret(spec.token_secret)
        else:
            own = token if spec.auth == "user_token" else None
        client = http_client(own, spec.timeout_seconds, traced=spec.scope == "internal")
        await stack.enter_async_context(client)
        toolset = mcp_toolset(server.name, spec.url, client, spec.timeout_seconds, server.process)
        await stack.enter_async_context(quiet_close(toolset))
        return toolset


# what may leave ----------------------------------------------------------------------


def check_arguments(args: dict[str, Any], inside: Iterable[str], limits: ExternalConfig) -> None:
    """Refuse arguments that are long, or that repeat a passage of our own sources."""
    if len(dump(args)) > limits.max_argument_chars:
        raise ToolFailed(
            f"refused: arguments for an outside service are limited to "
            f"{limits.max_argument_chars} characters; use a short query"
        )
    n = limits.max_copied_words
    given = set(runs("\n".join(strings(args)), n))  # together: a passage may be divided
    if given and any(not given.isdisjoint(runs(text, n)) for text in inside):
        raise ToolFailed(
            "refused: the arguments repeat a passage of an internal document, and this "
            "service is outside; describe what you look for in a few words of your own"
        )


_WORD = re.compile(r"\w+")
_LINE_NUMBER = re.compile(r"^\d+\t", re.MULTILINE)  # the core numbers the lines it returns


def runs(text: str, n: int) -> Iterator[tuple[str, ...]]:
    """Every run of `n` words, without case and punctuation."""
    words = _WORD.findall(_LINE_NUMBER.sub("", text).casefold())
    return zip(*(words[i:] for i in range(n)), strict=False)


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from strings(v)


# results -------------------------------------------------------------------------------


def plain(result: Any) -> Any:
    """A result as JSON data. Servers often send JSON as text; pictures are left out."""
    if isinstance(result, str):
        if result.lstrip()[:1] in ("{", "["):
            try:
                return json.loads(result)
            except ValueError:
                pass
        return result
    if isinstance(result, list):
        return [plain(r) for r in result if _is_data(r)]
    return result if _is_data(result) else "(a result that is not text)"


def _is_data(value: Any) -> bool:
    return value is None or isinstance(value, str | int | float | bool | dict | list)


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)
