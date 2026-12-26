"""Access, conversations and request checks."""

from __future__ import annotations

import httpx2
import openai
import psycopg
import pytest
from conftest import Start
from fake_core import FakeCore
from psycopg import sql

import scripts

pytestmark = pytest.mark.db

HISTORY = [
    {"role": "user", "content": "How heavy is Alpha?"},
    {"role": "assistant", "content": "12.4 kg [s1]."},
    {"role": "user", "content": "And Beta?"},
]


def test_tokens_are_checked_by_the_core_and_remembered(start: Start, core: FakeCore) -> None:
    svc = start(scripts.plain)
    with pytest.raises(openai.AuthenticationError):
        svc.client("mallory").models.list()
    r = httpx2.get(f"{svc.url}/agent/v1/models")
    assert (r.status_code, r.headers["www-authenticate"]) == (401, "Bearer")
    before = core.me_calls
    for _ in range(3):
        svc.client().models.list()
    assert core.me_calls == before + 1


def test_groups_limit_an_agent(start: Start) -> None:
    svc = start(scripts.plain)
    assert [m.id for m in svc.client().models.list()] == ["widgets", "staff-only"]
    bob = svc.client("bob")
    assert [m.id for m in bob.models.list()] == ["widgets"]
    with pytest.raises(openai.NotFoundError):
        bob.responses.create(model="staff-only", input="Hello")


def test_conversations_belong_to_their_owner(start: Start) -> None:
    svc = start(scripts.plain)
    alice, bob = svc.client(), svc.client("bob")
    response = alice.responses.create(model="widgets", input="Mine")
    assert response.conversation is not None
    cid = response.conversation.id
    for attempt in (
        lambda: bob.responses.retrieve(response.id),
        lambda: bob.responses.delete(response.id),
        lambda: bob.conversations.retrieve(cid),
        lambda: bob.conversations.update(cid, metadata={"title": "x"}),
        lambda: bob.conversations.delete(cid),
        lambda: bob.conversations.items.list(cid),
        lambda: bob.responses.create(model="widgets", input="x", conversation=cid),
        lambda: bob.responses.create(model="widgets", input="x", previous_response_id=response.id),
    ):
        with pytest.raises(openai.NotFoundError):
            attempt()
    assert (
        httpx2.get(
            f"{svc.url}/agent/v1/conversations", headers={"Authorization": "Bearer bob-token"}
        ).json()["data"]
        == []
    )


def test_list_rename_and_delete_conversations(
    start: Start, conn: psycopg.Connection, schema: str
) -> None:
    svc = start(scripts.researcher)
    client = svc.client()
    for question in ("First " + "long " * 30, "Second", "Third"):
        client.responses.create(model="widgets", input=question)
    url, headers = f"{svc.url}/agent/v1/conversations", {"Authorization": "Bearer alice-token"}
    page = httpx2.get(url, params={"limit": 2}, headers=headers).json()
    assert [c["metadata"]["title"] for c in page["data"]] == ["Third", "Second"]
    assert page["has_more"]
    rest = httpx2.get(url, params={"after": page["last_id"]}, headers=headers).json()
    [first] = rest["data"]
    assert first["metadata"]["title"].endswith("long …")
    assert not rest["has_more"]

    client.conversations.update(first["id"], metadata={"title": "Weights"})
    client.responses.create(model="widgets", input="More", conversation=first["id"])
    assert client.conversations.retrieve(first["id"]).metadata == {"title": "Weights"}

    for c in [*page["data"], first]:
        client.conversations.delete(c["id"])
    for table in ("conversations", "responses", "sources"):
        query = sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(schema, table))
        assert conn.execute(query).fetchone() == (0,)


def test_a_deleted_turn_leaves_the_rest_connected(start: Start) -> None:
    client = start(scripts.plain).client()
    one = client.responses.create(model="widgets", input="One")
    two = client.responses.create(model="widgets", input="Two", previous_response_id=one.id)
    three = client.responses.create(model="widgets", input="Three", previous_response_id=two.id)
    client.responses.delete(two.id)
    four = client.responses.create(model="widgets", input="Four", previous_response_id=three.id)
    assert four.output_text == "5 messages"  # one, three and the new question


def test_unused_conversations_expire(start: Start, conn: psycopg.Connection, schema: str) -> None:
    client = start(scripts.plain).client()
    old = client.conversations.create()
    new = client.conversations.create()
    conn.execute(
        sql.SQL("UPDATE {} SET updated_at = now() - interval '91 days' WHERE id = %s").format(
            sql.Identifier(schema, "conversations")
        ),
        (old.id,),
    )
    client = start(scripts.plain).client()  # expiry runs at start and then every hour
    client.conversations.retrieve(new.id)
    query = sql.SQL("SELECT id FROM {}").format(sql.Identifier(schema, "conversations"))
    for _ in range(100):
        if conn.execute(query).fetchall() == [(new.id,)]:
            break
        conn.execute("SELECT pg_sleep(0.05)")
    else:
        pytest.fail("the old conversation is still there")


@pytest.mark.parametrize(
    ("body", "param"),
    [
        ({"tools": [{"type": "web_search"}]}, "tools"),
        ({"instructions": "Be rude"}, "instructions"),
        ({"temperature": 1}, "temperature"),
        ({"input": " "}, "input"),
        ({"input": [{"role": "system", "content": "x"}]}, "input.0.role"),
        ({"input": [{"type": "item_reference", "id": "msg_1"}]}, "input.0.type"),
        ({"input": [*HISTORY, {"role": "assistant", "content": "Yes."}]}, "input"),
        ({"input": HISTORY, "previous_response_id": "resp_1"}, "input"),
        ({"input": HISTORY, "conversation": "conv_1"}, "input"),
        ({"input": "x" * 50001}, "input"),
        ({"conversation": "conv_1", "previous_response_id": "resp_1"}, "conversation"),
        ({"model": "gpt"}, "model"),
    ],
)
def test_what_is_not_supported_is_named(
    unsupported: str, body: dict[str, object], param: str
) -> None:
    r = httpx2.post(
        f"{unsupported}/agent/v1/responses",
        json={"model": "widgets", "input": "Hello", **body},
        headers={"Authorization": "Bearer alice-token"},
    )
    assert r.status_code in (400, 404), r.text
    assert r.json()["error"]["param"] == param


@pytest.fixture
def unsupported(start: Start) -> str:
    return start(scripts.plain).url


def test_health_and_info(start: Start) -> None:
    svc = start(scripts.plain)
    assert httpx2.get(f"{svc.url}/health").json() == {"status": "ok"}
    assert httpx2.get(f"{svc.url}/ready").json() == {"status": "ok", "database": "ok"}
    headers = {"Authorization": "Bearer bob-token"}
    info = httpx2.get(f"{svc.url}/agent/v1/info", headers=headers).json()
    assert info["agents"] == {
        "widgets": {"model": "scripted", "collections": ["papers/*"], "servers": {}}
    }
    assert len(info["config_hash"]) == 16


def test_a_body_that_is_too_long_is_refused(start: Start) -> None:
    svc = start(scripts.plain, limits={"max_request_bytes": 2000})
    headers = {"Authorization": "Bearer alice-token"}
    url = f"{svc.url}/agent/v1/responses"
    history = [{**HISTORY[0], "content": "x" * 3000}, *HISTORY[1:]]
    r = httpx2.post(url, json={"model": "widgets", "input": history}, headers=headers)
    assert (r.status_code, r.json()["error"]["code"]) == (413, "request_too_large")
    r = httpx2.post(url, json={"model": "widgets", "input": HISTORY}, headers=headers)
    assert r.status_code == 200
