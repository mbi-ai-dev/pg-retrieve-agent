"""The core's tools as the model sees them (docs/spec.md 5 and 11).

The calls go to the core's MCP server with the caller's own token. This module narrows
them to the agent's collections, asks for the fields citations need, and puts a source
handle on everything the model may cite.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field, replace
from typing import Any

import httpx2
from opentelemetry.propagate import get_global_textmap, inject
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelRetry, ToolFailed
from pydantic_ai.mcp import MCPToolset, ProcessToolCallback
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset

from pg_retrieve_agent.citations import SourceBook
from pg_retrieve_agent.config import Config
from pg_retrieve_agent.text import clean

log = logging.getLogger("pg_retrieve_agent.tools")

CORE = "core"
"""The `server_label` of the core's tools."""

TOOLS = {
    "list_collections", "search", "list_documents", "outline", "get_document", "get_chunk",
}  # fmt: skip
SCOPED = {"list_collections", "search", "list_documents"}
"""Tools that take `collections`; the others name one document or chunk."""
WITH_FIELDS = {"search", "get_chunk"}
"""Tools that return a document's `source` when asked. Listings do not (core v0.3.0), and
naming a field there would replace the listing fields of the collection's profile."""
HIDDEN = {
    "index", "expand", "expand_hits", "lex_ranker", "leg_weights", "protect", "explain",
}  # fmt: skip
"""Parameters for the evaluation, not for a model."""
CONNECT_S = 5.0
"""A server that does not answer must not hold up every turn."""
CLOSE_S = 2.0
"""Nor the end of one."""
MAX_PAGES = 20
"""A read over more pages is not divided: each page costs a call."""
NOISE = {"scores", "ranks", "index", "part", "fingerprint"}


@dataclass
class TurnState:
    """What the tools of one turn share with the engine."""

    collections: Sequence[str] | None
    book: SourceBook
    max_steps: int
    max_tool_calls: int
    raw: dict[str, Any] = field(default_factory=dict)  # results as received, by call id
    limited: str | None = None  # why the model had to answer without tools
    calls: int = 0
    pins: list[str] | None = None  # as of the last call of `pin` or `unpin` in this turn

    def count(self) -> None:
        """One more tool call; refused beyond the limit, also within one step."""
        if self.calls >= self.max_tool_calls:
            raise ToolFailed("refused: no more tool calls in this turn; answer from what you have")
        self.calls += 1


CallTool = Callable[..., Awaitable[Any]]


async def attempt(call: CallTool, name: str, args: dict[str, Any]) -> Any:
    """Call a server's tool; when the connection fails, the model is told."""
    try:
        return clean(await call(name, args))
    except (ApprovalRequired, CallDeferred, ModelRetry, ToolFailed):  # already for the model
        raise
    except Exception as exc:
        log.warning("tool call failed", extra={"tool": name, "error": type(exc).__name__})
        raise ToolFailed("unavailable: the server did not answer this call") from exc


class quiet_close[T]:  # noqa: N801
    """Opens a connection whose errors on closing are logged: the answer is there already."""

    def __init__(self, inner: AbstractAsyncContextManager[T]) -> None:
        self.inner = inner

    async def __aenter__(self) -> T:
        return await self.inner.__aenter__()

    async def __aexit__(self, *exc: Any) -> None:
        try:
            async with asyncio.timeout(CLOSE_S):
                await self.inner.__aexit__(*exc)
        except Exception as error:
            if error is not exc[1]:
                log.warning("connection not closed", extra={"error": type(error).__name__})


async def process(
    ctx: RunContext[TurnState], call: CallTool, name: str, args: dict[str, Any]
) -> Any:
    """One tool call: scope on the way in, scope and handles on the way out."""
    state = ctx.deps
    state.count()
    args = {k: v for k, v in args.items() if k not in HIDDEN}
    if name in SCOPED:
        args = scoped(args, state.collections)
    if name in WITH_FIELDS:
        fields = args.get("fields") or []
        if not isinstance(fields, list) or not all(isinstance(f, str) for f in fields):
            raise ToolFailed("invalid: fields must be a list of field names")
        args = {**args, "fields": sorted({*fields, "source"})}
    result = as_object(await attempt(call, name, args))
    if name not in SCOPED and not allowed(state.collections, str(result.get("collection"))):
        raise ToolFailed("not_found: no such document in the collections of this agent")
    if ctx.tool_call_id:
        state.raw[ctx.tool_call_id] = result
    if name == "get_document":
        parts, _ = await asyncio.gather(divide(call, result), find_source(call, result, state.book))
        if parts:
            head = {k: v for k, v in result.items() if k not in PART_FIELDS}
            return {**head, "parts": [_part(head, p, state.book) for p in parts]}
    return for_model(name, result, state.book)


PART_FIELDS = ("text", "lines", "pages", "heading_path", "line_cut")


async def divide(call: CallTool, read: dict[str, Any]) -> list[dict[str, Any]]:
    """The text of a read over several pages, divided by page; empty when it stays whole.

    The core is asked for the lines of each page. It widens a page by what may be on it, so
    a line that several pages claim gets them all.
    """
    pages, lines = read.get("pages"), read.get("lines")
    if not pages or not lines or not 0 < pages[1] - pages[0] < MAX_PAGES:
        return []
    texts = str(read.get("text")).split("\n")
    if len(texts) != lines[1] - lines[0] + 1:
        return []
    where = {"doc_id": read.get("doc_id"), "collection": read.get("collection")}
    numbers = range(pages[0], pages[1] + 1)
    found = await asyncio.gather(
        *(call("get_document", {**where, "pages": {"from": n, "to": n}}) for n in numbers),
        return_exceptions=True,
    )
    spans: list[list[int]] = [[] for _ in texts]
    for number, answer in zip(numbers, found, strict=True):
        if isinstance(answer, BaseException):
            if isinstance(answer, Exception) and "no_page" in str(answer):
                continue
            log.info("a read stays whole", extra={"error": type(answer).__name__})
            return []
        page = as_object(answer)
        if page.get("version") != read.get("version"):
            return []
        first, last = page["lines"]
        last = page["next"]["lines"]["to"] if page.get("next") else last
        for i in range(max(first, lines[0]), min(last, lines[1]) + 1):
            spans[i - lines[0]].append(number)

    parts: list[dict[str, Any]] = []
    for i, text in enumerate(texts):
        number = lines[0] + i
        blank = not text.partition("\t")[2].strip()
        span = [spans[i][0], spans[i][-1]] if spans[i] else None
        if parts and (blank or span == parts[-1]["pages"]):
            parts[-1]["text"] += "\n" + text
            parts[-1]["lines"][1] = number
        elif span is None:
            return []
        else:
            path = read.get("heading_path") if not parts else None  # known for the start only
            part = {"pages": span, "lines": [number, number], "heading_path": path, "text": text}
            parts.append(part)
    return parts if len(parts) > 1 else []


def _part(head: dict[str, Any], part: dict[str, Any], book: SourceBook) -> dict[str, Any]:
    cited = _cited({**head, **part}, book)
    return {k: cited[k] for k in ("handle", *part) if cited[k] is not None}


async def find_source(call: CallTool, read: dict[str, Any], book: SourceBook) -> None:
    """The link of a document that was opened without a search.

    `get_document` does not return `source`, but any chunk of the document does. Asked once
    per document; without an answer the citation still names the document.
    """
    doc = (str(read.get("collection")), str(read.get("doc_id")))
    if book.knows(doc):
        return
    where = {"doc_id": doc[1], "collection": doc[0]}
    try:
        outline = as_object(await call("outline", where))
        chunk = _first_chunk(outline.get("sections") or [])
        if chunk is None:
            return
        args = {"chunk_id": chunk, "fields": ["source"], "text": "snippet"}
        found = as_object(await call("get_chunk", args))
    except Exception as exc:  # the read itself succeeded
        log.info("no source for a citation", extra={"error": type(exc).__name__})
        return
    book.learn(doc, (found.get("fields") or {}).get("source"))


def _first_chunk(sections: Sequence[dict[str, Any]]) -> str | None:
    for section in sections:
        if section.get("chunks"):
            return str(section["chunks"][0])
        if below := _first_chunk(section.get("children") or []):
            return below
    return None


def as_object(result: Any) -> dict[str, Any]:
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            result = None
    if not isinstance(result, dict):
        raise ToolFailed("the document service sent an unexpected result")
    return result


def allowed(patterns: Sequence[str] | None, name: str) -> bool:
    """Whether a collection, or a whole `prefix/*`, lies within the agent's patterns."""
    return patterns is None or any(
        name == p or (p.endswith("/*") and name.startswith(p[:-1])) for p in patterns
    )


def scoped(args: dict[str, Any], patterns: Sequence[str] | None) -> dict[str, Any]:
    asked = args.get("collections")
    if patterns is None:
        return args
    if not asked:
        return {**args, "collections": list(patterns)}
    if not isinstance(asked, list) or not all(allowed(patterns, str(a)) for a in asked):
        raise ToolFailed(f"invalid: collections must lie within {', '.join(patterns)}")
    return args


def for_model(name: str, result: dict[str, Any], book: SourceBook) -> dict[str, Any]:
    """The result with handles, without what only an evaluation needs."""
    if name == "search":
        return {"hits": [_cited(h, book) for h in result.get("hits", [])]}
    if name == "list_documents":
        out = {k: v for k, v in result.items() if k != "documents"}
        return {**out, "documents": [_cited(d, book) for d in result.get("documents", [])]}
    if name in ("outline", "get_document", "get_chunk"):
        return _cited(result, book)
    return result


def _cited(found: dict[str, Any], book: SourceBook) -> dict[str, Any]:
    fields = dict(found.get("fields") or {})
    source = fields.pop("source", None)
    doc = f"{found.get('collection')}\n{found.get('doc_id')}"
    if found.get("chunk_id"):
        # the core makes the id from the document's, so two collections can have the same
        key = f"chunk\n{found.get('collection')}\n{found['chunk_id']}"
    elif found.get("text") is not None and found.get("lines"):
        first, last = found["lines"]
        key = f"lines\n{doc}\n{found.get('version')}\n{first}-{last}"
    else:
        key = f"document\n{doc}"
    out = {k: v for k, v in found.items() if k not in NOISE and k != "fields"}
    if fields:
        out["fields"] = fields
    return {"handle": book.add(key, found, source), **out}


def limit_reached(ctx: RunContext[TurnState]) -> bool:
    state = ctx.deps
    if ctx.run_step > state.max_steps:
        state.limited = "max_steps"
    elif state.calls >= state.max_tool_calls:
        state.limited = "max_tool_calls"
    return state.limited is not None


async def offer(ctx: RunContext[TurnState], tools: list[ToolDefinition]) -> list[ToolDefinition]:
    """The tools for the next model call; none when a limit is reached, so it must answer."""
    if limit_reached(ctx):
        return []
    return [_without_hidden(t) for t in tools if t.name in TOOLS]


def _without_hidden(tool: ToolDefinition) -> ToolDefinition:
    schema = tool.parameters_json_schema
    properties = {k: v for k, v in schema.get("properties", {}).items() if k not in HIDDEN}
    return replace(tool, parameters_json_schema={**schema, "properties": properties})


async def _trace(request: httpx2.Request) -> None:
    inject(request.headers)


async def _same_origin(response: httpx2.Response) -> None:
    """The MCP client follows redirects; tokens and queries must not reach another host."""
    if response.has_redirect_location:
        here = response.request.url
        there = here.join(response.headers["location"])
        if (there.scheme, there.host, there.port) != (here.scheme, here.host, here.port):
            raise httpx2.RequestError("redirect to another origin", request=response.request)


class _NoTrace(httpx2.AsyncClient):
    """Sends no trace context. The MCP library writes it into `_meta` of its messages."""

    async def send(self, request: httpx2.Request, **options: Any) -> httpx2.Response:
        body = await request.aread()
        if body and (stripped := _without_trace(body)) != body:
            headers = {k: v for k, v in request.headers.items() if k != "content-length"}
            request = httpx2.Request(
                request.method,
                request.url,
                headers=headers,
                content=stripped,
                extensions=request.extensions,
            )
        return await super().send(request, **options)


def _without_trace(body: bytes) -> bytes:
    message = json.loads(body)
    names = {"traceparent", "tracestate", "baggage", *get_global_textmap().fields}
    found = False
    for one in message if isinstance(message, list) else [message]:
        params = one.get("params") if isinstance(one, dict) else None
        meta = params.get("_meta") if isinstance(params, dict) else None
        if not isinstance(meta, dict):
            continue
        for name in names & set(meta):
            del meta[name]
            found = True
    return json.dumps(message, ensure_ascii=False).encode() if found else body


def http_client(
    token: str | None, timeout: float, *, traced: bool, agent_token: str | None = None
) -> httpx2.AsyncClient:
    """A client for one turn, so that no token outlives it. `agent_token`: the core only."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if agent_token:
        headers["X-PGR-Agent-Token"] = agent_token
    return (httpx2.AsyncClient if traced else _NoTrace)(
        headers=headers,
        timeout=timeout,
        event_hooks={"request": [_trace] if traced else [], "response": [_same_origin]},
    )


def mcp_toolset(
    name: str, url: str, client: httpx2.AsyncClient, timeout: float, process: ProcessToolCallback
) -> MCPToolset[TurnState]:
    return MCPToolset(
        url,
        id=name,
        http_client=client,
        process_tool_call=process,
        tool_error_behavior="failed",
        prefer_tasks=False,
        init_timeout=min(timeout, CONNECT_S),
        read_timeout=timeout,
    )


def core_server(config: Config, client: httpx2.AsyncClient) -> MCPToolset[TurnState]:
    core = config.core
    return mcp_toolset(CORE, core.mcp_url, client, core.timeout_seconds, process)


def core_tools(server: MCPToolset[TurnState]) -> AbstractToolset[TurnState]:
    return server.prepared(offer)
