"""A small stand-in for the pg-retrieve service: `/v1/me` and the MCP tools, over HTTP."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.types import CallToolResult, TextContent
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

USERS = {
    "alice-token": {"subject": "local:alice", "groups": [{"name": "staff"}]},
    "bob-token": {"subject": "local:bob", "groups": []},
}

CHUNKS = {
    "c-alpha": {
        "chunk_id": "c-alpha", "collection": "papers/widgets", "doc_id": "alpha", "version": 1,
        "title": "The Alpha widget", "heading_path": ["Results"], "lines": [10, 14],
        "pages": [3, 3], "text": "The Alpha widget has a mass of 12.4 kg.",
    },
    "c-secret": {
        "chunk_id": "c-secret", "collection": "private/plans", "doc_id": "plan", "version": 1,
        "title": "Plans", "heading_path": [], "lines": [1, 2], "pages": None, "text": "Secret.",
    },
}  # fmt: skip
PASSAGE = (
    "After the long winter the committee weighed every widget twice in the old laboratory and "
    "wrote each result into one green book that nobody was allowed to take home before the final "
    "meeting in the spring of the following year."
)
"""The text of a restricted chunk, 41 words. Served only when `rights` is set."""
AGENT_TOKEN = "agent-full-text"
SOURCES = {"alpha": {"url": "https://example.org/alpha.pdf"}, "plan": None}
LONG = {
    1: "# The long report", 2: "", 3: "The Beta widget has a mass of 15.1 kg.", 4: "",
    5: "Its colour was hard to measure, as this paragraph over two pages explains.", 6: "",
    7: "The colour is green.", 8: "", 9: "The Gamma widget has a mass of 17.9 kg.",
}  # fmt: skip
LONG_PAGES = {4: (1, 5), 5: (5, 8), 6: (9, 9)}  # page -> lines


class FakeCore:
    """Records what it was asked, with the token and trace of every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], str, str | None]] = []
        self.me_calls = 0
        self.delay = 0.0
        self.pages_fail = False
        self.mcp_status: int | None = None  # answers every MCP request with this error
        self.readable = {"papers/widgets", "private/plans"}  # collections of every user
        self.url = ""
        self.rights: dict[str, str | None] | None = None
        """By document; None: a core without restricted text, or with it switched off."""
        self.agent_tokens: list[str | None] = []

    def marks(self, request: Any, doc_id: str) -> dict[str, Any]:
        """`rights` and `text_limited`, as core 0.5 adds them."""
        if self.rights is None:
            return {}
        rights = self.rights.get(doc_id)
        full = request.headers.get("x-pgr-agent-token") == AGENT_TOKEN
        return {"rights": rights, "text_limited": rights != "cc-by" and not full}

    def long(self, pages: dict[str, int] | None) -> CallToolResult:
        if self.pages_fail and pages:
            return CallToolResult(content=[TextContent(type="text", text="busy")], is_error=True)
        first, last = LONG_PAGES[pages["from"]] if pages else (1, 9)
        head = {"collection": "papers/widgets", "doc_id": "long", "title": "The long report"}
        text = "\n".join(f"{n}\t{LONG[n]}" for n in range(first, last + 1))
        where = {"lines": [first, last], "pages": [pages["from"]] * 2 if pages else [4, 6]}
        return result(
            {**head, **where, "version": 1, "heading_path": [], "text": text, "next": None}
        )

    def app(self) -> ASGIApp:
        server = MCPServer("fake-core")

        def record(ctx: Context, name: str, args: dict[str, Any]) -> None:
            request: Any = ctx.request_context.request
            token = request.headers.get("authorization", "")
            self.agent_tokens.append(request.headers.get("x-pgr-agent-token"))
            self.calls.append((name, args, token, request.headers.get("traceparent")))

        @server.tool(structured_output=False)
        def list_collections(ctx: Context, collections: list[str] | None = None) -> CallToolResult:
            record(ctx, "list_collections", {"collections": collections})
            found = {
                "name": "papers/widgets", "description": "Papers about widgets", "documents": 2,
                "guidance": "Masses are in kg.",
                "fields": {"year": {"type": "int", "range": [1990, 2000]}},
            }  # fmt: skip
            plans = {"name": "private/plans", "description": "Plans", "documents": 1}
            asked = [p.removesuffix("*") for p in collections or [""]]
            return result(
                {
                    "collections": [
                        c
                        for c in (found, plans)
                        if c["name"] in self.readable and str(c["name"]).startswith(tuple(asked))
                    ]
                }
            )

        @server.tool(structured_output=False)
        async def search(
            ctx: Context,
            lex: list[str] | None = None,
            vec: list[str] | None = None,
            collections: list[str] | None = None,
            fields: list[str] | None = None,
            explain: bool = False,
        ) -> CallToolResult:
            record(ctx, "search", {"lex": lex, "collections": collections, "fields": fields})
            await asyncio.sleep(self.delay)
            chunk = dict(CHUNKS["c-alpha"])
            text = chunk.pop("text")
            hit = {**chunk, "snippet": {"text": text}, "scores": {"final": 0.5}}
            hit["fields"] = {"source": SOURCES["alpha"]}
            asked = [{"text": q, "source": "original"} for q in lex or []]
            return result({"hits": [hit], "queries": {"lex": asked, "vec": []}})

        @server.tool(structured_output=False)
        def get_chunk(
            ctx: Context, chunk_id: str, fields: list[str] | None = None
        ) -> CallToolResult:
            record(ctx, "get_chunk", {"chunk_id": chunk_id})
            if chunk_id not in CHUNKS:
                text = TextContent(type="text", text="not_found: no such chunk")
                return CallToolResult(content=[text], is_error=True)
            chunk = dict(CHUNKS[chunk_id])
            marks = self.marks(ctx.request_context.request, str(chunk["doc_id"]))
            if marks and chunk_id == "c-alpha":
                chunk["text"] = PASSAGE
            if marks.get("text_limited"):
                chunk["snippet"] = {"text": str(chunk.pop("text"))[:200], "lines": [10, 14]}
            chunk |= marks
            return result({**chunk, "fields": {"source": SOURCES[str(chunk["doc_id"])]}})

        @server.tool(structured_output=False)
        def list_documents(
            ctx: Context, collections: list[str] | None = None, fields: list[str] | None = None
        ) -> CallToolResult:
            record(ctx, "list_documents", {"collections": collections, "fields": fields})
            entry = {"collection": "papers/widgets", "doc_id": "alpha", "title": "The Alpha widget"}
            return result({"documents": [{**entry, "fields": {"year": 1995}}], "next": None})

        @server.tool(structured_output=False)
        def outline(ctx: Context, doc_id: str, collection: str | None = None) -> CallToolResult:
            record(ctx, "outline", {"doc_id": doc_id})
            below = {"title": "Results", "chunks": ["c-alpha"], "children": []}
            top = {"title": "The Alpha widget", "chunks": [], "children": [below]}
            head = {"collection": "papers/widgets", "doc_id": doc_id, "title": "The Alpha widget"}
            return result({**head, "sections": [top]})

        @server.tool(structured_output=False)
        def get_document(
            ctx: Context,
            doc_id: str,
            collection: str | None = None,
            pages: dict[str, int] | None = None,
        ) -> CallToolResult:  # like the core, without `source`
            record(ctx, "get_document", {"doc_id": doc_id, "pages": pages})
            if doc_id == "long":
                return self.long(pages)
            chunk = {k: v for k, v in CHUNKS["c-alpha"].items() if k != "chunk_id"}
            text = str(chunk["text"])
            if marks := self.marks(ctx.request_context.request, doc_id):
                text = PASSAGE
            if marks.get("text_limited"):
                return result({**chunk, **marks, "text": None, "next": None})
            return result({**chunk, **marks, "text": f"10\t{text}", "next": None})

        @server.tool()
        def delete_everything() -> str:
            raise AssertionError("not a tool of the agent")

        async def me(request: Request) -> Response:
            self.me_calls += 1
            user = USERS.get(request.headers.get("authorization", "").removeprefix("Bearer "))
            return JSONResponse(user or {"error": "unauthenticated"}, 200 if user else 401)

        server.custom_route("/v1/me", methods=["GET"])(me)
        app = server.streamable_http_app(json_response=True, stateless_http=True)

        async def failing(scope: Any, receive: Any, send: Any) -> None:
            if self.mcp_status and scope.get("path") == "/mcp":
                await JSONResponse({"error": "no"}, self.mcp_status)(scope, receive, send)
            else:
                await app(scope, receive, send)

        return failing


def result(body: dict[str, Any]) -> CallToolResult:
    """Like the core: the text of a read follows the JSON as a block of its own."""
    apart = "chunk_id" not in body and body.get("text") is not None
    head = {k: v for k, v in body.items() if k != "text"} if apart else body
    blocks = [TextContent(type="text", text=json.dumps(head))]
    if apart:
        blocks.append(TextContent(type="text", text=body["text"]))
    return CallToolResult(content=[*blocks], structured_content=body)


@contextmanager
def serve(app: ASGIApp) -> Iterator[str]:
    """Run an application on a free local port, in a thread."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(
        uvicorn.Config(app, log_config=None, access_log=False, timeout_graceful_shutdown=2)
    )
    thread = threading.Thread(target=lambda: asyncio.run(server.serve([sock])), daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the test server did not start")
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
