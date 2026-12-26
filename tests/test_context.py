"""What the model sees of earlier turns: stubs, pins and the size of a request."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from conftest import Start, configuration
from fake_core import CHUNKS, FakeCore
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo

import scripts
from pg_retrieve_agent.context import (
    DROPPED,
    NO_ACCESS,
    SHORTENED,
    TOO_LONG,
    Access,
    ContextError,
    View,
    _size,
    fit,
)

LONG = "The widget was weighed again. " * 20


def chunk(n: int, text: str = LONG) -> dict[str, Any]:
    return {"handle": f"s{n}", "chunk_id": f"c{n}", "doc_id": "d", "title": "T", "text": text}


def turn(n: int, *results: Any, tool: str = "get_chunk") -> list[ModelMessage]:
    """A question, one step with these results, and an answer."""
    returns = [ToolReturnPart(tool, r, tool_call_id=f"{n}-{i}") for i, r in enumerate(results)]
    return [
        ModelRequest(parts=[UserPromptPart(f"question {n}")]),
        ModelResponse(parts=[TextPart("I look.")]),
        ModelRequest(parts=returns),
        ModelResponse(parts=[TextPart(f"answer {n} [s{n}]")]),
    ]


def contents(view: View) -> list[Any]:
    return [
        p.content
        for m in view.messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]


def full(view: View) -> list[str]:
    return [c["handle"] for c in contents(view) if "text" in c]


def prompts(view: View) -> list[Any]:
    return [
        p.content
        for m in view.messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart)
    ]


def conversation(turns: int) -> list[ModelMessage]:
    """Finished turns, then a new question."""
    done = [m for n in range(1, turns + 1) for m in turn(n, chunk(n))]
    return [*done, ModelRequest(parts=[UserPromptPart("now")])]


def test_results_of_older_turns_become_stubs() -> None:
    messages = conversation(3)
    view = fit(messages, 2, None)
    assert full(view) == ["s3"]
    stub = {"handle": "s1", "doc_id": "d", "title": "T", "chunk_id": "c1", "note": SHORTENED}
    assert contents(view)[0] == stub
    assert prompts(view) == ["question 1", "question 2", "question 3", "now"]
    assert full(fit(messages, 1, None)) == []
    assert full(fit(messages, 4, None)) == ["s1", "s2", "s3"]
    assert full(View(messages)) == ["s1", "s2", "s3"]  # the record is not touched


def test_stubs_of_other_results() -> None:
    hits = {"hits": [{**chunk(1), "snippet": {"text": LONG}}, chunk(2)]}
    other = {"handle": "s3", "result": LONG}
    messages = [*turn(1, hits, other, "refused", {"collections": [LONG]}), *conversation(1)]
    found, code, short, bare = contents(fit(messages, 1, None))[:4]
    assert [h["handle"] for h in found["hits"]] == ["s1", "s2"]
    assert LONG not in json.dumps(found)
    assert code == {"handle": "s3", "note": SHORTENED}
    assert short == "refused"
    assert bare == {"note": SHORTENED}


def test_parts_of_a_long_read_become_stubs_of_their_document() -> None:
    read = {"collection": "c", "doc_id": "d", "title": "T", "parts": [chunk(1), chunk(2)]}
    pin = turn(2, {"pinned": "s2"}, tool="pin")
    found = contents(fit([*turn(1, read), *pin, *conversation(1)], 1, None))[0]
    assert (found["collection"], found["doc_id"]) == ("c", "d")  # to read it again
    assert ["text" in p for p in found["parts"]] == [False, True]


def test_a_pinned_source_stays_once() -> None:
    hits = {"hits": [chunk(1), chunk(2)]}
    pin = turn(2, {"pinned": "s1"}, tool="pin")
    messages = [*turn(1, hits), *pin, *turn(3, chunk(1)), *conversation(0)]
    view = fit(messages, 1, None)
    assert view.pinned == ["s1"]
    assert full(view) == ["s1"]  # the later reading of the two
    assert "text" not in contents(view)[0]["hits"][0]
    unpin = turn(4, {"unpinned": "s1"}, tool="unpin")
    assert full(fit([*messages[:-1], *unpin, messages[-1]], 1, None)) == []


def test_a_request_is_made_to_fit() -> None:
    messages = conversation(4)
    size = sum(_size(m) for m in messages)
    assert full(fit(messages, 9, size)) == ["s1", "s2", "s3", "s4"]
    # shortened from the oldest, no more than needed
    assert full(fit(messages, 9, size - 100)) == ["s2", "s3", "s4"]
    # then whole turns, and the model is told
    view = fit(messages, 9, 550)
    assert view.dropped_turns > 0
    assert prompts(view)[0] == DROPPED
    assert prompts(view)[-1] == "now"
    for budget in range(200, size, 7):  # it always fits, whatever the limit
        assert sum(_size(m) for m in fit(messages, 9, budget).messages) <= budget
    with pytest.raises(ContextError):
        fit(messages, 9, 20)


def test_what_was_just_read_goes_last() -> None:
    step = turn(2, chunk(2), chunk(3))[:3]
    messages = [*turn(1, chunk(1)), *step]
    size = sum(_size(m) for m in step)
    view = fit(messages, 2, size + 100)  # no room even for the stubs of turn 1
    assert full(view) == ["s2", "s3"]
    assert view.dropped_turns == 1
    view = fit(messages, 2, size - 100)
    assert full(view) == ["s3"]
    assert contents(view)[0]["note"] == TOO_LONG


def test_one_huge_result_does_not_push_out_the_others() -> None:
    huge = [*turn(1, chunk(1)), *turn(2, chunk(2, LONG * 50))[:3]]
    view = fit(huge, 2, 5 * len(LONG))
    assert full(view) == ["s1"]
    assert (len(view.too_long), view.dropped_turns) == (1, 0)


def test_pinned_turns_are_not_dropped() -> None:
    pin = turn(2, {"pinned": "s1"}, tool="pin")
    later = [m for n in range(3, 9) for m in turn(n, chunk(n))]
    view = fit([*turn(1, chunk(1)), *pin, *later, *conversation(0)], 1, 1300)
    assert view.dropped_turns > 0
    assert full(view) == ["s1"]


@pytest.mark.parametrize("name", ["agent", "core"])
def test_reserved_server_names(name: str) -> None:
    server = {"url": "http://x/mcp", "scope": "internal", "tools": ["a"], "prefix": "other"}
    with pytest.raises(ValueError, match="is taken"):
        configuration("http://core", servers={name: server})


# through the service -------------------------------------------------------------------


def _question(messages: list[ModelMessage]) -> str:
    asked = [p for m in messages for p in m.parts if isinstance(p, UserPromptPart)]
    return str(asked[-1].content)


async def reader(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Any]:
    """Does what the question says, then reports which tool results it still sees in full."""
    question = _question(messages)
    done = scripts.returns(messages)
    if question in ("read", "pin") and not done:
        yield scripts.call(0, "get_chunk", chunk_id="c-alpha")
    elif question in ("plans", "pin plans") and not done:
        yield scripts.call(0, "get_chunk", chunk_id="c-secret")
    elif question == "pin plans" and len(done) == 1:
        yield scripts.call(0, "pin", handle="s1")
    elif question == "pin" and len(done) == 1:
        yield scripts.call(0, "pin", handle="[s1]")
    else:
        seen = [
            "text" in p.content
            for m in messages
            for p in m.parts
            if isinstance(p, ToolReturnPart) and isinstance(p.content, dict)
        ]
        yield json.dumps(seen)


@pytest.fixture
def long_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(CHUNKS["c-alpha"], "text", LONG)


@pytest.mark.db
def test_old_results_are_shortened_and_read_again(start: Start, long_chunk: None) -> None:
    client = start(reader).client()
    seen, reports, last = [], [], None
    for question in ("read", "hello", "hello", "read"):
        last = client.responses.create(
            model="widgets", input=question, previous_response_id=last.id if last else None
        )
        seen.append(json.loads(last.output_text))
        reports.append(last.model_extra["pg_retrieve"]["context"])  # type: ignore[index]
    assert seen == [[True], [True], [False], [False, True]]
    assert [r["shortened"] for r in reports] == [0, 0, 1, 1]
    assert [r["read_again"] for r in reports] == [0, 0, 0, 1]
    assert last is not None
    # the record keeps what was received
    first = client.conversations.items.list(last.conversation.id, order="asc").data[1]  # type: ignore[union-attr]
    assert LONG.strip() in str(first.output)  # type: ignore[union-attr]


@pytest.mark.db
def test_the_model_can_pin(start: Start, long_chunk: None) -> None:
    client = start(reader).client()
    last = client.responses.create(model="widgets", input="pin")
    call = last.output[1]
    assert call.type == "mcp_call"
    assert (call.server_label, call.name, call.status) == ("agent", "pin", "completed")
    for _ in range(3):
        last = client.responses.create(model="widgets", input="hello", previous_response_id=last.id)
    assert json.loads(last.output_text)[0] is True
    assert last.model_extra["pg_retrieve"]["context"]["pinned"] == ["s1"]  # type: ignore[index]


@pytest.mark.db
def test_pins_are_limited(start: Start, long_chunk: None) -> None:
    client = start(reader, context={"pinned_tokens": 100}).client()
    call = client.responses.create(model="widgets", input="pin").output[1]
    assert call.type == "mcp_call"
    assert call.status == "failed"
    assert "too long together" in str(call.error)


@pytest.mark.db
def test_a_turn_that_cannot_fit_fails(start: Start) -> None:
    models = {
        "endpoints": {"main": {"base_url": "http://127.0.0.1:9/v1"}},
        "chat": {"large": {"endpoint": "main", "model": "scripted", "context_tokens": 300}},
    }
    client = start(
        reader, models=models, limits={"max_output_tokens": 100}, context={"pinned_tokens": 100}
    ).client()
    response = client.responses.create(model="widgets", input="hello")
    assert response.status == "failed"
    assert response.error is not None
    assert response.error.code == "context_length_exceeded"  # type: ignore[comparison-overlap]


def seen(response: Any) -> list[bool]:
    return list(json.loads(response.output_text))


@pytest.mark.db
@pytest.mark.parametrize("question", ["plans", "pin plans"])
def test_another_agent_does_not_see_what_it_may_not_read(start: Start, question: str) -> None:
    client = start(reader).client()
    first = client.responses.create(model="staff-only", input=question)
    assert seen(first)[0] is True
    other = client.responses.create(model="widgets", input="hi", previous_response_id=first.id)
    assert seen(other)[0] is False
    assert other.model_extra["pg_retrieve"]["context"]["no_access"] == 1  # type: ignore[index]
    back = client.responses.create(model="staff-only", input="hi", previous_response_id=other.id)
    assert seen(back)[0] is True  # the record is whole


@pytest.mark.db
@pytest.mark.parametrize("question", ["read", "pin"])
def test_lost_access_hides_stored_text(start: Start, core: FakeCore, question: str) -> None:
    client = start(reader).client()
    first = client.responses.create(model="widgets", input=question)
    assert seen(first)[0] is True
    core.readable.discard("papers/widgets")
    after = client.responses.create(model="widgets", input="hi", previous_response_id=first.id)
    assert seen(after)[0] is False


def test_what_is_closed_is_hidden_and_nothing_else() -> None:
    items = {
        1: {"server": "core", "collection": "a"},
        2: {"server": "core", "collection": "b"},
        3: {"server": "code"},
        4: {"server": "wiki"},
    }
    access = Access({"a"}, {"code"})
    closed = access.closed(items)
    assert closed == {"s2", "s4"}
    listed = {"collections": [{"name": "a"}, {"name": "b", "description": "secret"}]}
    results = [{"hits": [chunk(1), chunk(2)]}, chunk(2, "short"), {"handle": "s3", "result": "x"}]
    record = turn(1, *results, {"handle": "s4", "result": "secret"}, listed)
    record[1] = ModelResponse(parts=[ThinkingPart("It says ..."), TextPart("I look.")])
    messages, count = access.hide(record, closed)
    hits, short, code, wiki, collections = contents(View(messages))
    assert ["text" in h for h in hits["hits"]] == [True, False]
    assert short == {
        "handle": "s2",
        "doc_id": "d",
        "title": "T",
        "chunk_id": "c2",
        "note": NO_ACCESS,
    }
    assert code == {"handle": "s3", "result": "x"}
    assert wiki == {"handle": "s4", "note": NO_ACCESS}
    assert collections == {"collections": [{"name": "a"}]}
    assert count == 4
    assert messages[1].parts == [TextPart("I look.")]  # reasoning may quote
    assert access.hide(record, set())[0][0] == record[0]


@pytest.mark.db
def test_pins_of_one_step_are_limited_together(
    start: Start, long_chunk: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    beta = {**CHUNKS["c-alpha"], "chunk_id": "c-beta", "doc_id": "alpha", "text": LONG}
    monkeypatch.setitem(CHUNKS, "c-beta", beta)
    client = start(scripts.pins_all, context={"pinned_tokens": 400}).client()  # one, not two
    response = client.responses.create(model="widgets", input="Pin them")
    pins = [i for i in response.output if i.type == "mcp_call" and i.name == "pin"]
    assert sorted(str(i.status) for i in pins) == ["completed", "failed"]
    assert len(response.model_extra["pg_retrieve"]["context"]["pinned"]) == 1  # type: ignore[index]


def test_a_note_of_the_library_is_not_a_question() -> None:
    first, step = turn(1, chunk(1)), turn(2, chunk(2))[:2]
    result = ToolReturnPart("get_chunk", chunk(2), tool_call_id="2-0")
    note = UserPromptPart("<system>The tools are no longer available</system>")
    messages = [*first, *step, ModelRequest(parts=[result, note])]
    assert full(fit(messages, 2, None)) == ["s1", "s2"]  # turn 1 is still the one before
    fitted = 0
    for budget in range(50, sum(_size(m) for m in messages), 7):
        try:
            view = fit(messages, 2, budget)
        except ContextError:
            continue
        fitted += 1
        assert "question 2" in prompts(view)
    assert fitted > 50
