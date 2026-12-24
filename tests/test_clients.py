"""What common clients of the Responses API need (docs/spec.md 3.1 and 3.2)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2
import openai
import psycopg
import pytest
from conftest import Running, Start
from psycopg import sql
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider

import scripts

pytestmark = pytest.mark.db


def post(svc: Running, **body: Any) -> dict[str, Any]:
    r = httpx2.post(
        f"{svc.url}/agent/v1/responses",
        json={"model": "widgets", **body},
        headers={"Authorization": "Bearer alice-token"},
    )
    assert r.status_code == 200, r.text
    answer: dict[str, Any] = r.json()
    return answer


def text(response: dict[str, Any]) -> str:
    return str(response["output"][-1]["content"][0]["text"])


def test_an_empty_list_of_tools_is_accepted(start: Start) -> None:
    assert text(post(start(scripts.plain), input="Hello", tools=[])) == "1 messages"


def test_arguments_of_a_call_follow_in_their_own_event(start: Start) -> None:
    client = start(scripts.researcher).client()
    with client.responses.create(model="widgets", input="How heavy?", stream=True) as stream:
        events = list(stream)
    added = [e.item for e in events if e.type == "response.output_item.added"]
    sent = [e.arguments for e in events if e.type == "response.mcp_call_arguments.done"]
    done = [e.item for e in events if e.type == "response.output_item.done"]
    assert [i.arguments for i in added if i.type == "mcp_call"] == ["", "", ""]
    assert sorted(i.arguments for i in done if i.type == "mcp_call") == sorted(sent)
    assert '"c-alpha"' in sent[1]


def test_usage_has_the_fields_of_the_current_sdk(start: Start) -> None:
    usage = post(start(scripts.plain), input="Hello")["usage"]
    assert usage["input_tokens_details"] == {"cached_tokens": 0, "cache_write_tokens": 0}


def test_a_client_sends_back_the_whole_conversation(
    start: Start, conn: psycopg.Connection, schema: str
) -> None:
    svc = start(scripts.researcher)
    first = post(svc, input="How heavy is Alpha?", store=False)
    calls = [i for i in first["output"] if i["type"] == "mcp_call"]
    assert calls

    svc = start(scripts.echo)
    question = {"role": "user", "content": [{"type": "input_text", "text": "Sure?"}]}
    asked = [{"role": "user", "content": "How heavy is Alpha?"}, *first["output"], question]
    second = post(svc, input=asked, store=True)
    assert text(second) == (  # neither tool results nor the old handle
        "request: How heavy is Alpha? | response: The mass is 12.4 kg. Done. | request: Sure?"
    )
    assert (second["store"], second["conversation"]) == (False, None)
    with pytest.raises(openai.NotFoundError):
        svc.client().responses.retrieve(second["id"])
    query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(schema, "conversations"))
    assert conn.execute(query).fetchone() == (0,)


def test_messages_of_a_history_take_turns(start: Start) -> None:
    said = [
        ("assistant", "Welcome!"),
        ("user", "One"),
        ("user", "Two"),
        ("assistant", "Three [s1, s2]"),
        ("assistant", " "),
        ("assistant", "Four"),
        ("user", "Five"),
        ("user", "Six"),
    ]
    response = post(start(scripts.echo), input=[{"role": r, "content": c} for r, c in said])
    assert text(response) == "request: One\n\nTwo | response: Three\n\nFour | request: Five\n\nSix"


def test_sources_of_a_turn_with_history_are_its_own(start: Start) -> None:
    history = [
        {"role": "user", "content": "How heavy is Beta?"},
        {"role": "assistant", "content": "3 kg [s1]."},
        {"role": "user", "content": "And Alpha?"},
    ]
    response = post(start(scripts.researcher), input=history)
    [note] = response["output"][-1]["content"][0]["annotations"]
    assert note["pg_retrieve"]["doc_id"] == "alpha"


def test_pydantic_ai_streams_and_continues(start: Start) -> None:
    svc = start(scripts.researcher)
    provider = OpenAIProvider(base_url=f"{svc.url}/agent/v1", api_key="alice-token")
    agent = Agent(OpenAIResponsesModel("widgets", provider=provider))

    async def talk() -> list[str]:
        async with agent.run_stream("How heavy is Alpha?") as run:
            first = await run.get_output()
        again = await agent.run("Sure?", message_history=run.all_messages())
        return [first, again.output]

    assert asyncio.run(talk()) == ["The mass is 12.4 kg [s1]. Done."] * 2
