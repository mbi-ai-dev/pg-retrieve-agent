"""Turns that meet an error: they end properly, are stored, and block nothing."""

from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
from collections.abc import Iterator
from typing import Any

import httpx2
import openai
import psycopg
import pytest
from conftest import Start, configuration
from fake_core import CHUNKS, FakeCore, serve
from fake_servers import SOURCE_TOKEN, source_code
from psycopg import sql
from psycopg_pool import PoolTimeout
from pydantic_ai.exceptions import ModelRetry, ToolFailed
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

import scripts
from pg_retrieve_agent import servers, store, tools
from pg_retrieve_agent.app import create_app
from pg_retrieve_agent.telemetry import setup_telemetry
from pg_retrieve_agent.tools import attempt
from pg_retrieve_agent.turn import Runner

pytestmark = pytest.mark.db

GONE = psycopg.OperationalError("the connection is lost")


def ask(client: openai.OpenAI, text: str = "Go", **more: Any) -> Any:
    return client.responses.create(model="widgets", input=text, **more)


# storing -------------------------------------------------------------------------------


def test_characters_that_cannot_be_stored(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(CHUNKS["c-alpha"], "text", "12\x004 kg")
    svc = start(scripts.dirty)
    r = httpx2.post(
        f"{svc.url}/agent/v1/responses",
        content=b'{"model": "widgets", "input": "How \\u0000 heavy \\ud800?"}',
        headers={"Authorization": "Bearer alice-token"},
    )
    assert r.status_code == 200, r.text
    first = r.json()
    text = first["output"][-1]["content"][0]
    assert text["text"] == "a\ufffdb\ufffdc [s1]"
    [note] = text["annotations"]
    assert text["text"][note["start_index"] : note["end_index"]] == "[s1]"
    client = svc.client()
    assert client.responses.retrieve(first["id"]).status == "completed"
    with client.responses.create(
        model="widgets", input="Again", previous_response_id=first["id"], stream=True
    ) as stream:
        assert list(stream)[-1].type == "response.completed"


@pytest.fixture
def failures(monkeypatch: pytest.MonkeyPatch) -> list[Exception]:
    """The errors that the next attempts to store a turn meet."""
    left: list[Exception] = []
    finish = store.Store.finish

    async def fails(self: store.Store, *args: Any) -> None:
        if left:
            raise left.pop()
        await finish(self, *args)

    monkeypatch.setattr(store.Store, "finish", fails)
    monkeypatch.setattr(store, "STORE_AGAIN_S", (0.01, 0.01), raising=False)
    return left


def test_storing_is_tried_again(start: Start, failures: list[Exception]) -> None:
    client = start(scripts.plain).client()
    failures += [GONE, GONE]
    first = ask(client)
    assert (first.status, first.store) == ("completed", True)
    assert client.responses.retrieve(first.id).output_text == "1 messages"
    assert ask(client, previous_response_id=first.id).output_text == "3 messages"


@pytest.mark.parametrize("errors", [[GONE] * 3, [ValueError("not JSON")]])
def test_a_turn_that_is_not_stored_says_so_and_blocks_nothing(
    start: Start, failures: list[Exception], errors: list[Exception]
) -> None:
    client = start(scripts.plain).client()
    failures += errors
    first = ask(client)
    assert (first.status, first.output_text, first.store) == ("completed", "1 messages", False)
    deadline = time.monotonic() + 5
    while client.responses.retrieve(first.id).status == "in_progress":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert client.responses.retrieve(first.id).status == "failed"
    assert ask(client, conversation=first.conversation.id).status == "completed"


def test_a_running_response_cannot_be_deleted(start: Start) -> None:
    client = start(scripts.slow).client()
    with client.responses.create(model="widgets", input="Go", stream=True) as stream:
        begun: Any = next(iter(stream))
        with pytest.raises(openai.ConflictError):
            client.responses.delete(begun.response.id)
    deadline = time.monotonic() + 5
    while client.responses.retrieve(begun.response.id).status == "in_progress":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    client.responses.delete(begun.response.id)


def test_a_turn_given_up_does_not_store_its_end(
    start: Start, conn: psycopg.Connection, schema: str
) -> None:
    client = start(scripts.slow, limits={"turn_seconds": 1}).client()
    with client.responses.create(model="widgets", input="Go", stream=True) as stream:
        begun: Any = next(iter(stream))
        conn.execute(
            sql.SQL("UPDATE {} SET status = 'failed'").format(sql.Identifier(schema, "responses"))
        )
        list(stream)
    query = sql.SQL("SELECT status, messages FROM {}").format(sql.Identifier(schema, "responses"))
    assert conn.execute(query).fetchall() == [("failed", [])]
    assert begun.response.id


def test_shutdown_waits_for_a_turn_that_is_being_stored(
    core: FakeCore, schema: str, test_dsn: str, conn: psycopg.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    storing = threading.Event()
    finish = store.Store.finish

    async def slowly(self: store.Store, *args: Any) -> None:
        storing.set()
        await asyncio.sleep(3)  # longer than the web server waits for its connections
        await finish(self, *args)

    monkeypatch.setattr(store.Store, "finish", slowly)
    config = configuration(core.url, schema)
    model = FunctionModel(stream_function=scripts.plain)
    app = create_app(
        config, conninfo=test_dsn, telemetry=setup_telemetry(config, {}), models={"large": model}
    )

    def post(url: str) -> None:
        with contextlib.suppress(httpx2.HTTPError):  # the service stops
            httpx2.post(
                f"{url}/agent/v1/responses",
                json={"model": "widgets", "input": "Go"},
                headers={"Authorization": "Bearer alice-token"},
                timeout=10,
            )

    with serve(app) as url:
        client = threading.Thread(target=post, args=(url,))
        client.start()
        assert storing.wait(10)
    client.join(10)
    query = sql.SQL("SELECT status FROM {}").format(sql.Identifier(schema, "responses"))
    assert conn.execute(query).fetchall() == [("completed",)]


# tools and models ------------------------------------------------------------------------


def test_a_model_may_correct_its_calls(start: Start) -> None:
    response = ask(start(scripts.clumsy).client())
    assert (response.status, response.output_text) == ("completed", "Done.")
    errors = [str(i.error) for i in response.output if i.type == "mcp_call" and i.name == "search"]
    assert len(errors) == 2
    assert all("fields must be a list" in e for e in errors)


def test_a_timeout_of_the_core_is_told_to_the_model(start: Start, core: FakeCore) -> None:
    core.delay = 2
    response = ask(start(scripts.searches, core={"timeout_seconds": 0.5}).client())
    assert (response.status, response.output_text) == ("completed", "Done.")
    assert re.search("unavailable|timed out", str(response.output[0].error))


def test_limits_end_a_turn_as_incomplete(start: Start) -> None:
    response = ask(start(scripts.cut_off).client())
    assert (response.status, response.output_text) == ("incomplete", "I look. ")
    assert response.incomplete_details.reason == "max_output_tokens"
    response = ask(start(scripts.stubborn, limits={"max_steps": 2}).client())
    assert response.status == "incomplete"
    assert response.incomplete_details.reason == "max_steps"


# further servers -------------------------------------------------------------------------


@contextlib.contextmanager
def unreliable(on: bytes, how: str) -> Iterator[str]:
    """The source code server, which `hangs` or `breaks` at requests with `on` in them."""
    _, app = source_code()

    async def wrapped(scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        body, more = b"", True
        while more:
            message = await receive()
            body += message.get("body", b"")
            more = message.get("more_body", False)
        if on in body and how == "hangs":
            await asyncio.sleep(3)
        if on in body and how == "breaks":
            length = (b"content-length", b"1000")
            kind = (b"content-type", b"application/json")
            await send({"type": "http.response.start", "status": 200, "headers": [length, kind]})
            await send({"type": "http.response.body", "body": b"{", "more_body": True})
            raise ConnectionError
        given = False

        async def again() -> Any:
            nonlocal given
            if given:
                return await receive()
            given = True
            return {"type": "http.request", "body": body, "more_body": False}

        await app(scope, again, send)

    with serve(wrapped) as url:
        yield url


async def finder(messages: list[ModelMessage], info: AgentInfo) -> Any:
    if any(t.name == "source_find" for t in info.function_tools) and not scripts.returns(messages):
        yield scripts.call(0, "source_find", name="WEIGHT")
    else:
        yield "Done."


@pytest.mark.parametrize("how", ["hangs", "breaks"])
@pytest.mark.parametrize("on", [b"tools/list", b"tools/call"])
def test_an_unreliable_server_does_not_cost_the_answer(
    start: Start, monkeypatch: pytest.MonkeyPatch, on: bytes, how: str
) -> None:
    monkeypatch.setenv("TEST_SOURCE_TOKEN", SOURCE_TOKEN)
    with unreliable(on, how) as url:
        server = {
            "url": f"{url}/mcp", "scope": "internal", "tools": ["find"], "timeout_seconds": 0.5,
        }  # fmt: skip
        agents = {"widgets": {"model": "large", "servers": ["source"]}}
        response = ask(start(finder, servers={"source": server}, agents=agents).client())
    assert (response.status, response.output_text) == ("completed", "Done.")
    if on == b"tools/call":
        assert re.search("unavailable|timed out|closed", str(response.output[0].error))


@pytest.mark.parametrize("error", [httpx2.ReadTimeout(""), OSError("secret host")])
def test_errors_of_a_connection_become_tool_errors(error: Exception) -> None:
    async def call(name: str, args: dict[str, Any]) -> Any:
        raise error

    with pytest.raises(ToolFailed, match=r"^unavailable: ") as told:
        asyncio.run(attempt(call, "search", {}))
    assert "secret" not in str(told.value)


@pytest.mark.parametrize("told", [ToolFailed("not_found: x"), ModelRetry("try y")])
def test_errors_meant_for_the_model_stay(told: Exception) -> None:
    async def call(name: str, args: dict[str, Any]) -> Any:
        raise told

    with pytest.raises(type(told), match=str(told)):
        asyncio.run(attempt(call, "search", {}))


def test_servers_that_hang_cost_little_time(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (tools, servers):
        monkeypatch.setattr(module, "CONNECT_S", 0.5, raising=False)
    with unreliable(b"tools/list", "hangs") as one, unreliable(b"tools/list", "hangs") as two:
        config = {
            name: {"url": f"{url}/mcp", "scope": "internal", "tools": ["find"]}
            for name, url in (("one", one), ("two", two))
        }
        agents = {"widgets": {"model": "large", "servers": ["one", "two"]}}
        client = start(scripts.plain, servers=config, agents=agents).client()
        began = time.monotonic()
        response = ask(client)
        took = time.monotonic() - began
    assert response.status == "completed"
    assert took < 2.5  # one after the other, and until they answer: more than 6


def test_calls_of_one_step_are_limited(start: Start, core: FakeCore) -> None:
    response = ask(start(scripts.eager, limits={"max_tool_calls": 2}).client())
    assert (response.status, response.incomplete_details.reason) == ("incomplete", "max_tool_calls")
    assert response.output_text == "Done."
    assert [name for name, *_ in core.calls].count("search") == 2
    errors = [i.error for i in response.output if i.type == "mcp_call" and i.status == "failed"]
    assert len(errors) == 6
    assert "no more tool calls" in str(errors[0])


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (PoolTimeout("no connection to host db"), 503, "database_unavailable"),
        (GONE, 503, "database_unavailable"),
        (RuntimeError("secret detail"), 500, "server_error"),
    ],
)
def test_errors_have_the_documented_form(
    start: Start, monkeypatch: pytest.MonkeyPatch, error: Exception, status: int, code: str
) -> None:
    async def fails(*args: Any) -> None:
        raise error

    monkeypatch.setattr(store.Store, "conversations", fails)
    url = f"{start(scripts.plain).url}/agent/v1/conversations"
    r = httpx2.get(url, headers={"Authorization": "Bearer alice-token"})
    assert (r.status_code, r.json()["error"]["code"]) == (status, code)
    assert ("retry-after" in r.headers) == (status == 503)
    assert str(error) not in r.text


def test_an_id_that_the_database_refuses(start: Start) -> None:
    url = f"{start(scripts.plain).url}/agent/v1/responses/resp%00"
    r = httpx2.get(url, headers={"Authorization": "Bearer alice-token"})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_value")


@pytest.mark.db
@pytest.mark.parametrize("status", [401, 500])
def test_a_core_that_refuses_mcp_fails_the_turn(start: Start, core: FakeCore, status: int) -> None:
    core.mcp_status = status
    client = start(scripts.plain).client().with_options(timeout=10)
    response = client.responses.create(model="widgets", input="Hello")
    assert response.status == "failed"
    assert response.error
    assert response.error.code == "server_error"


@pytest.mark.db
def test_a_turn_that_dies_ends_its_stream(start: Start, monkeypatch: pytest.MonkeyPatch) -> None:
    def dies(self: Runner) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(Runner, "_close_items", dies)
    client = start(scripts.plain).client().with_options(timeout=10)
    list(client.responses.create(model="widgets", input="Hello", stream=True))  # it ends
