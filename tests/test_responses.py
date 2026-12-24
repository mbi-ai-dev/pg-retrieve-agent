"""Turns through the API, read with the official OpenAI client."""

from __future__ import annotations

import json
import time
from typing import Any

import openai
import psycopg
import pytest
from conftest import Start
from fake_core import FakeCore
from opentelemetry.trace import SpanKind
from psycopg import sql

import scripts

pytestmark = pytest.mark.db


def test_a_streamed_turn(start: Start, core: FakeCore) -> None:
    svc = start(scripts.researcher)
    with svc.client().responses.create(
        model="widgets", input="How heavy is Alpha?", stream=True
    ) as stream:
        events = list(stream)
    kinds = [e.type for e in events]
    assert kinds[:2] == ["response.created", "response.in_progress"]
    assert [e.sequence_number for e in events] == list(range(len(events)))

    last = events[-1]
    assert last.type == "response.completed"
    response = last.response
    assert [i.type for i in response.output] == ["mcp_call", "mcp_call", "mcp_call", "message"]
    search, chunk, missing = response.output[:3]
    assert search.type == chunk.type == missing.type == "mcp_call"
    assert (search.name, search.server_label, search.status) == ("search", "core", "completed")
    assert json.loads(search.output or "")["hits"][0]["scores"]  # as received, for the evaluation
    assert missing.status == "failed"
    assert "not_found" in str(missing.error)

    assert response.output_text == "The mass is 12.4 kg [s1]. Done."  # s77 does not exist
    assert "".join(e.delta for e in events if e.type == "response.output_text.delta") == (
        response.output_text
    )
    message = response.output[3]
    assert message.type == "message"
    text = message.content[0]
    assert text.type == "output_text"
    [note] = text.annotations
    assert note.type == "url_citation"
    assert note.url == "https://example.org/alpha.pdf"
    assert text.text[note.start_index : note.end_index] == "[s1]"
    details: dict[str, Any] = note.pg_retrieve  # type: ignore[attr-defined]
    assert (details["doc_id"], details["pages"]) == ("alpha", [3, 3])
    assert kinds.count("response.output_text.annotation.added") == 1
    assert response.usage is not None
    assert response.usage.output_tokens > 0


def test_the_core_gets_the_callers_token_scope_and_trace(start: Start, core: FakeCore) -> None:
    svc = start(scripts.researcher)
    svc.client("bob").responses.create(model="widgets", input="How heavy is Alpha?")
    assert {token for _, _, token, _ in core.calls} == {"Bearer bob-token"}
    calls = {name: args for name, args, _, _ in core.calls}
    assert calls["list_collections"]["collections"] == ["papers/*"]
    assert calls["search"]["collections"] == ["papers/*"]
    assert calls["search"]["fields"] == ["source"]

    deadline = time.monotonic() + 5  # the server span ends just after the client has its answer
    while not (found := [s for s in svc.spans.get_finished_spans() if s.kind is SpanKind.SERVER]):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    spans, server = svc.spans.get_finished_spans(), found[0]
    assert server.name == "POST /agent/v1/responses"
    assert server.context is not None
    trace_id = f"{server.context.trace_id:032x}"
    assert all(trace and trace.split("-")[1] == trace_id for _, _, _, trace in core.calls)
    names = {s.name for s in spans}
    assert any(n.startswith("invoke_agent") for n in names)
    assert any(n.startswith("execute_tool") for n in names)
    dumped = " ".join(s.to_json() for s in spans)
    assert "How heavy" not in dumped  # no content by default
    assert "12.4" not in dumped
    assert "bob-token" not in dumped


def test_token_usage_is_a_metric(start: Start) -> None:
    svc = start(scripts.researcher)
    response = svc.client().responses.create(model="widgets", input="How heavy is Alpha?")
    data = svc.metrics.get_metrics_data()
    assert data is not None
    (points,) = [
        metric.data.data_points
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "gen_ai.client.token.usage"
    ]
    used = {(p.attributes or {})["gen_ai.token.type"]: p.sum for p in points}  # type: ignore[union-attr]
    assert response.usage is not None
    assert used == {"input": response.usage.input_tokens, "output": response.usage.output_tokens}
    assert used["output"] > 0


def test_a_document_read_without_a_search_is_linked(start: Start, core: FakeCore) -> None:
    client = start(scripts.browser).client()
    first = client.responses.create(model="widgets", input="How heavy is Alpha?")
    again = client.responses.create(model="widgets", input="Really?", previous_response_id=first.id)
    for response in (first, again):
        note = response.output[-1].content[0].annotations[0]  # type: ignore[union-attr, index]
        assert note.url == "https://example.org/alpha.pdf"  # type: ignore[union-attr]
    calls = [(name, args) for name, args, _, _ in core.calls]
    assert [name for name, _ in calls].count("outline") == 1  # looked up once, not shown
    assert dict(calls)["list_documents"]["fields"] is None
    assert [i.type for i in first.output] == ["mcp_call", "mcp_call", "message"]


def test_a_long_read_is_cited_by_the_page_of_the_passage(start: Start, core: FakeCore) -> None:
    client = start(scripts.long_reader).client()
    response = client.responses.create(model="widgets", input="How heavy is Gamma?")
    note = response.output[-1].content[0].annotations[0]  # type: ignore[union-attr, index]
    details = note.pg_retrieve  # type: ignore[union-attr]
    assert (details["pages"], details["lines"]) == ([6, 6], [9, 9])
    assert details["title"] == "The long report"

    core.pages_fail = True  # then the whole read is one source, as wide as it was
    response = client.responses.create(model="widgets", input="How heavy is Gamma?")
    note = response.output[-1].content[0].annotations[0]  # type: ignore[union-attr, index]
    assert note.pg_retrieve["pages"] == [4, 6]  # type: ignore[union-attr]


def test_an_agent_stays_in_its_collections(start: Start, core: FakeCore) -> None:
    svc = start(scripts.prober)
    response = svc.client().responses.create(model="widgets", input="Read the plans")
    assert [i.status for i in response.output[:2]] == ["failed", "failed"]  # type: ignore[union-attr]
    assert "Secret" not in response.model_dump_json()
    assert "search" not in {name for name, _, _, _ in core.calls}
    assert response.output_text == (
        "Nothing. Tools: get_chunk, get_document, list_collections, list_documents, outline,"
        " pin, search, unpin"
    )


def test_conversations_continue_and_branch(start: Start) -> None:
    client = start(scripts.plain).client()
    first = client.responses.create(model="widgets", input="One")
    second = client.responses.create(model="widgets", input="Two", previous_response_id=first.id)
    assert first.conversation is not None
    third = client.responses.create(
        model="widgets", input="Three", conversation=first.conversation.id
    )
    assert [r.output_text for r in (first, second, third)] == [
        "1 messages", "3 messages", "5 messages",
    ]  # fmt: skip
    assert third.previous_response_id == second.id
    branch = client.responses.create(model="widgets", input="Again", previous_response_id=first.id)
    assert branch.output_text == "3 messages"
    items = client.conversations.items.list(first.conversation.id, order="asc", limit=3)
    texts = [i.content[0].text for i in items]  # type: ignore[union-attr, index]
    assert texts == ["One", "1 messages", "Again", "3 messages"]  # the newest branch, two pages


def test_handles_continue_over_turns(start: Start) -> None:
    client = start(scripts.researcher).client()
    first = client.responses.create(model="widgets", input="How heavy is Alpha?")
    second = client.responses.create(
        model="widgets", input="Are you sure?", previous_response_id=first.id
    )
    assert second.output_text == first.output_text
    text = second.output[-1].content[0]  # type: ignore[union-attr, index]
    assert len(text.annotations) == 1  # type: ignore[union-attr]


def test_limits_end_with_an_answer(start: Start) -> None:
    svc = start(scripts.never_done, limits={"max_steps": 3})
    response = svc.client().responses.create(model="widgets", input="Search on")
    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_steps"  # type: ignore[comparison-overlap]
    assert [i.type for i in response.output] == ["mcp_call"] * 3 + ["message"]
    assert response.output_text == "This is what I found [s1]."

    svc = start(scripts.never_done, limits={"max_tool_calls": 2})
    response = svc.client().responses.create(model="widgets", input="Search on")
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_tool_calls"


def test_time_limit_keeps_what_was_said(start: Start) -> None:
    client = start(scripts.slow, limits={"turn_seconds": 0.5}).client()
    response = client.responses.create(model="widgets", input="Take your time")
    assert (response.status, response.output_text) == ("incomplete", "Beginning. ")
    assert client.responses.retrieve(response.id).output_text == "Beginning. "


def test_a_failed_turn_does_not_leak_details(start: Start) -> None:
    client = start(scripts.broken).client()
    with client.responses.create(model="widgets", input="Go", stream=True) as stream:
        events = list(stream)
    assert events[-1].type == "response.failed"
    assert events[-1].response.error is not None
    assert events[-1].response.error.message == "the turn failed"
    assert "secret detail" not in str(events)
    stored = client.responses.retrieve(events[-1].response.id)
    assert (stored.status, stored.output_text) == ("failed", "Half an ")


def test_leaving_the_stream_cancels_the_turn(start: Start) -> None:
    client = start(scripts.slow).client()
    with client.responses.create(model="widgets", input="Go", stream=True) as stream:
        for event in stream:
            if event.type == "response.created":
                response_id = event.response.id
            if event.type == "response.output_text.delta":
                break
        conversation = client.responses.retrieve(response_id).conversation
        assert conversation is not None
        with pytest.raises(openai.ConflictError):  # one turn at a time
            client.responses.create(model="widgets", input="Me too", conversation=conversation.id)
    deadline = time.monotonic() + 5
    while (r := client.responses.retrieve(response_id)).status == "in_progress":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert (r.status, r.output_text) == ("incomplete", "Beginning. ")


def test_store_false_keeps_nothing(start: Start, conn: psycopg.Connection, schema: str) -> None:
    client = start(scripts.researcher).client()
    response = client.responses.create(model="widgets", input="Alpha?", store=False)
    assert "[s1]" in response.output_text
    for table in ("conversations", "responses", "sources"):
        query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(schema, table))
        assert conn.execute(query).fetchone() == (0,)
    with pytest.raises(openai.NotFoundError):
        client.responses.retrieve(response.id)
