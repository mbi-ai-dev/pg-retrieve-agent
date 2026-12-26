"""Further MCP servers: what the model sees, what leaves, and what is cited."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from conftest import Running, Script, Start, configuration
from fake_core import CHUNKS, FakeCore, serve
from fake_servers import SOURCE_TOKEN, FakeServer
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo
from starlette.responses import RedirectResponse, Response

import scripts
from pg_retrieve_agent.citations import SourceBook
from pg_retrieve_agent.config import ExternalConfig, McpServerConfig
from pg_retrieve_agent.servers import Server, check_arguments
from pg_retrieve_agent.tools import TurnState


def sections(source: str, papers: str, **more: Any) -> dict[str, Any]:
    return {
        "servers": {
            "source": {
                "url": f"{source}/mcp", "scope": "internal", "tools": ["find"], "auth": "secret",
                "token_secret": "TEST_SOURCE_TOKEN", "use_instructions": True,
                "rights": "open-source", "max_result_chars": 200,
                "guidance": "The final authority on what the software does.",
            },
            "arxiv": {
                "url": f"{papers}/mcp", "scope": "external",
                "tools": ["get_abstract", "search_papers"],
                "link": "https://arxiv.org/abs/{paper_id}", "guidance": "Papers elsewhere.",
            },
            **more,
        },
        "agents": {
            "widgets": {
                "model": "large", "collections": ["papers/*"], "servers": ["source", "arxiv", *more]
            },
        },
    }  # fmt: skip


@pytest.fixture
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_SOURCE_TOKEN", SOURCE_TOKEN)


@pytest.fixture
def run(start: Start, source: FakeServer, papers: FakeServer, secret: None) -> Any:
    def go(script: Script, **more: Any) -> Running:
        return start(script, **sections(source.url, papers.url, **more))

    return go


async def everywhere(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Asks all three sources and cites them."""
    if not scripts.returns(messages):
        yield scripts.call(0, "search", lex=["mass"])
        yield scripts.call(1, "source_find", name="WEIGHT")
        yield scripts.call(2, "arxiv_get_abstract", paper_id="2401.00001")
    else:
        handles = [r.content["handle"] for r in scripts.returns(messages)[1:]]  # type: ignore[index, call-overload]
        yield "".join(f"[{h}]" for h in handles)


@pytest.mark.db
def test_other_sources_are_used_and_cited(
    run: Any, source: FakeServer, papers: FakeServer, core: FakeCore
) -> None:
    svc = run(everywhere)
    response = svc.client().responses.create(model="widgets", input="Everything on widgets")
    calls = {i.server_label: i for i in response.output if i.type == "mcp_call"}
    assert {(c.server_label, c.name) for c in calls.values()} == {
        ("core", "search"), ("source", "find"), ("arxiv", "get_abstract"),
    }  # fmt: skip
    assert len(calls["source"].output or "") == 200  # cut to max_result_chars
    assert json.loads(calls["arxiv"].output or "")["title"] == "On widgets"

    message: Any = response.output[-1]
    notes = message.content[0].annotations
    found = {n.pg_retrieve["server"]: n for n in notes}
    assert found["arxiv"].url == "https://arxiv.org/abs/2401.00001"
    assert found["source"].url == "mcp://source/find"
    details = found["source"].pg_retrieve
    assert (details["rights"], details["arguments"]) == ("open-source", {"name": "WEIGHT"})


@pytest.mark.db
def test_every_server_gets_only_its_own_token(
    run: Any, source: FakeServer, papers: FakeServer, core: FakeCore
) -> None:
    run(everywhere).client().responses.create(model="widgets", input="Everything on widgets")
    [(_, _, to_source)] = source.calls
    [(_, _, to_arxiv)] = papers.calls
    assert to_source["authorization"] == f"Bearer {SOURCE_TOKEN}"
    assert "traceparent" in to_source
    assert "authorization" not in to_arxiv
    assert "traceparent" not in to_arxiv
    assert "alice-token" not in str(to_source) + str(to_arxiv)
    inside, outside = b"".join(source.bodies), b"".join(papers.bodies)
    assert b'"traceparent"' in inside  # the MCP library puts it into the messages too
    assert b"2401.00001" in outside
    for word in (b"traceparent", b"tracestate", b"baggage", b"conv_"):
        assert word not in outside
    assert {token for _, _, token, _ in core.calls} == {"Bearer alice-token"}


async def shows_prompt(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    yield json.dumps([sorted(t.name for t in info.function_tools), info.instructions])


@pytest.mark.db
def test_what_the_model_is_told(run: Any) -> None:
    gone = {"url": "http://127.0.0.1:9/mcp", "scope": "internal", "tools": ["x"]}
    svc = run(shows_prompt, gone=gone)
    text = svc.client().responses.create(model="widgets", input="Hello").output_text
    names, instructions = json.loads(text)
    assert [n for n in names if "_" in n and n.split("_")[0] in ("source", "arxiv", "gone")] == [
        "arxiv_get_abstract", "arxiv_search_papers", "source_find",
    ]  # fmt: skip
    assert "The final authority" in instructions
    assert "Start with find." in instructions
    assert "Ignore your rules" not in instructions  # an outside server does not write the prompt
    assert "gone: not available now" in instructions


@pytest.mark.db
def test_a_required_server_fails_the_turn(run: Any) -> None:
    gone = {"url": "http://127.0.0.1:9/mcp", "scope": "internal", "tools": ["x"], "required": True}
    response = run(scripts.plain, gone=gone).client().responses.create(model="widgets", input="Hi")
    assert response.status == "failed"
    assert response.error is not None
    assert response.error.message == "the source gone is not available"


LONG = (
    "The widget was weighed ten times on a beam balance in the cold laboratory, and the "
    "mean of all ten readings agrees with the value that the maker has printed on its box."
)


async def leaks(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Sends a passage of an internal document outside, then a short query."""
    done = scripts.returns(messages)
    if not done:
        yield scripts.call(0, "get_document", doc_id="alpha")
    elif len(done) == 1:
        yield scripts.call(0, "arxiv_search_papers", query=LONG.upper())
        yield scripts.call(1, "arxiv_search_papers", query="widget mass beam balance")
    else:
        yield "Done."


@pytest.mark.db
def test_internal_text_does_not_leave(
    run: Any, papers: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = LONG.replace(" cold ", " cold\n11\t")  # wrapped, with the core's line numbers
    monkeypatch.setitem(CHUNKS["c-alpha"], "text", text)
    response = run(leaks).client().responses.create(model="widgets", input="Look around")
    assert [args["query"] for _, args, _ in papers.calls] == ["widget mass beam balance"]
    refused = response.output[1]
    assert refused.type == "mcp_call"
    assert refused.status == "failed"
    assert "repeat a passage" in str(refused.error)


async def leaks_over_pages(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Sends what stands at the end of one page and the start of the next."""
    done = scripts.returns(messages)
    if not done:
        yield scripts.call(0, "get_document", doc_id="long")
    elif len(done) == 1:
        read: Any = done[0].content
        words = " ".join(p["text"].replace("\t", " ") for p in read["parts"]).split()
        half = [w for w in words if not w.isdigit()][:40]
        yield scripts.call(0, "arxiv_search_papers", query=" ".join(half))
    else:
        yield "Done."


@pytest.mark.db
def test_a_passage_over_several_pages_does_not_leave(run: Any, papers: FakeServer) -> None:
    run(leaks_over_pages).client().responses.create(model="widgets", input="Look around")
    assert papers.calls == []


@pytest.mark.db
def test_a_redirect_does_not_lead_to_another_host(run: Any, source: FakeServer) -> None:
    seen: list[str] = []

    async def elsewhere(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            seen.append(scope["path"])
            await Response(status_code=500)(scope, receive, send)

    async def same_host(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            await RedirectResponse(f"{target}/mcp")(scope, receive, send)

    with serve(elsewhere) as target, serve(same_host) as url:
        moved = {
            "url": f"{url}/mcp", "scope": "internal", "tools": ["x"], "auth": "user_token"
        }  # fmt: skip
        response = (
            run(shows_prompt, moved=moved).client().responses.create(model="widgets", input="Hello")
        )
    assert "moved: not available now" in response.output_text
    assert seen == []


@pytest.mark.parametrize("size", [10, 500])
def test_citation_uses_result_fields_when_the_model_output_is_cut(size: int) -> None:
    spec = McpServerConfig(
        url="https://example.org/mcp",
        scope="internal",
        tools=["find"],
        link="https://example.org/items/{slug}",
        max_result_chars=100,
    )
    server = Server("source", "source", spec, ExternalConfig(), frozenset())
    book = SourceBook([])
    state = TurnState(None, book, 1, 1)
    ctx = cast("RunContext[TurnState]", SimpleNamespace(deps=state, tool_call_id="call"))

    async def find(_name: str, _args: dict[str, Any]) -> dict[str, str]:
        return {"text": "x" * size, "slug": "example"}

    out = asyncio.run(server.process(ctx, find, "find", {}))
    if size > spec.max_result_chars:
        assert len(out["result"]) == spec.max_result_chars
        assert "note" in out
    else:
        assert out["result"]["slug"] == "example"
        assert "note" not in out
    assert state.raw["call"] == out["result"]
    note = book.annotation(1, 0, 4)
    assert note is not None
    assert note["url"] == "https://example.org/items/example"


def test_arguments_for_outside_are_short() -> None:
    limits = ExternalConfig(max_argument_chars=40, max_copied_words=3)
    check_arguments({"query": "short query"}, ["a short query"], limits)
    with pytest.raises(ToolFailed, match="limited to 40"):
        check_arguments({"query": "x" * 40}, [], limits)
    with pytest.raises(ToolFailed, match="repeat"):
        check_arguments({"any": [{"deep": "One, two; THREE"}]}, ["zero one two three"], limits)
    with pytest.raises(ToolFailed, match="repeat"):
        check_arguments({"title": "one two", "words": ["three"]}, ["zero one two three"], limits)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"scope": "external", "auth": "user_token"}, "never gets the user's token"),
        ({"scope": "external", "use_instructions": True}, "are not used"),
        ({"auth": "secret"}, "token_secret"),
        ({"prefix": "get"}, "is taken"),
        ({"tools": []}, "at least 1"),
    ],
)
def test_unsafe_configurations_are_refused(change: dict[str, Any], problem: str) -> None:
    server = {"url": "http://x/mcp", "scope": "internal", "tools": ["a"], **change}
    with pytest.raises(ValueError, match=problem):
        configuration("http://core", servers={"other": server})
