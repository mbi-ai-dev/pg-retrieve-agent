"""Turns and tokens per principal and for the deployment (docs/spec.md 10)."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import httpx2
import openai
import psycopg
import pytest
from conftest import Running, Start, configuration
from psycopg import sql

import scripts
from pg_retrieve_agent import migrate, quotas

pytestmark = pytest.mark.db


def ask(svc: Running, user: str = "alice", **more: Any) -> Any:
    return svc.client(user).responses.create(model="widgets", input="Go", **more)


def refused(svc: Running, user: str = "alice") -> openai.RateLimitError:
    with pytest.raises(openai.RateLimitError) as caught:
        ask(svc, user)
    assert caught.value.code == "rate_limit_exceeded"
    return caught.value


def usage(svc: Running, user: str = "alice") -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {user}-token"}
    found: dict[str, Any] = httpx2.get(f"{svc.url}/agent/v1/info", headers=headers).json()["usage"]
    return found


def run(conn: psycopg.Connection, schema: str, query: str) -> Any:
    return conn.execute(sql.SQL(query).format(sql.Identifier(schema)))


def test_turns_of_a_principal(start: Start, conn: psycopg.Connection, schema: str) -> None:
    svc = start(scripts.plain, quotas={"principal": {"turns_per_hour": 2}})
    ask(svc)
    ask(svc, store=False)
    error = refused(svc)
    assert "your limit for this hour" in error.message
    assert 1 <= int(error.response.headers["retry-after"]) <= 3601
    assert usage(svc)["hour"]["turns"] == 2  # the refused one is not counted
    kept = run(conn, schema, "SELECT count(*) FROM {}.conversations").fetchone()
    assert kept == (1,)
    ask(svc, "bob")


def test_a_new_day(start: Start, conn: psycopg.Connection, schema: str) -> None:
    quota = {"turns_per_hour": 1, "turns_per_day": 1}
    svc = start(scripts.plain, quotas={"principal": quota})
    ask(svc)
    error = refused(svc)
    assert "for this day" in error.message  # the longer wait
    now = datetime.now(UTC)
    left = 86400 - (now.hour * 3600 + now.minute * 60 + now.second)
    assert abs(int(error.response.headers["retry-after"]) - left) < 10
    run(conn, schema, "UPDATE {}.usage SET hour = hour - interval '24 hours'")
    ask(svc)


def test_tokens_are_counted_when_the_turn_ends(start: Start) -> None:
    svc = start(scripts.researcher, quotas={"principal": {"tokens_per_day": 1}})
    response = ask(svc)
    assert response.status == "completed"  # the last turn may exceed the limit
    assert usage(svc)["day"]["tokens"] == response.usage.total_tokens > 0
    refused(svc)
    ask(svc, "bob")


def test_a_failed_turn_counts(start: Start) -> None:
    async def fails(messages: Any, info: Any) -> Any:
        raise RuntimeError
        yield

    svc = start(fails, quotas={"principal": {"turns_per_hour": 1}})
    assert ask(svc).status == "failed"
    refused(svc)


def test_the_deployment(start: Start) -> None:
    svc = start(scripts.plain, quotas={"deployment": {"turns_per_day": 2}})
    ask(svc)
    ask(svc, "bob")
    assert "the limit of this service for this day" in refused(svc).message
    assert usage(svc)["day"]["max_turns"] is None  # only one's own is shown


@pytest.mark.parametrize("scope", ["principal", "deployment"])
def test_parallel_requests_do_not_get_past(
    start: Start, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    add = quotas.add

    async def slowly(*args: Any, **counts: Any) -> None:
        await add(*args, **counts)
        if counts.get("turns"):
            await asyncio.sleep(0.2)  # counted, but others cannot see it yet

    monkeypatch.setattr(quotas, "add", slowly)
    svc = start(scripts.plain, quotas={scope: {"turns_per_hour": 1}})
    users = ["alice"] * 4 if scope == "principal" else ["alice", "bob"] * 2

    def attempt(user: str) -> str:
        try:
            return str(ask(svc, user).status)
        except openai.RateLimitError:
            return "refused"

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(attempt, users))
    assert sorted(results) == ["completed"] + ["refused"] * 3


def test_what_does_not_start_is_not_counted(start: Start) -> None:
    svc = start(scripts.plain)
    with pytest.raises(openai.NotFoundError):
        ask(svc, conversation="conv_none")
    assert usage(svc)["day"]["turns"] == 0


def test_info_shows_hour_and_day(start: Start, conn: psycopg.Connection, schema: str) -> None:
    quota = {"turns_per_hour": 9, "tokens_per_day": 70}
    svc = start(scripts.plain, quotas={"principal": quota})
    run(
        conn, schema,
        "INSERT INTO {}.usage SELECT h, 'local:alice', 3, 50 FROM unnest(ARRAY["
        " date_trunc('hour', now(), 'UTC'), date_trunc('day', now(), 'UTC') - interval '1 hour'"
        "]) h",
    )  # fmt: skip
    found = usage(svc)
    assert found["hour"].pop("resets_at") - time.time() <= 3600
    assert found["day"].pop("resets_at") % 86400 == 0
    assert found == {
        "hour": {"turns": 3, "max_turns": 9, "tokens": 50, "max_tokens": None},
        "day": {"turns": 3, "max_turns": None, "tokens": 50, "max_tokens": 70},
    }


def test_old_counts_are_deleted_also_without_retention(
    start: Start, conn: psycopg.Connection, schema: str
) -> None:
    migrate.migrate(conn, schema)
    run(
        conn, schema,
        "INSERT INTO {}.usage SELECT now() - make_interval(hours => h), 'alice', 1, 1"
        " FROM unnest(ARRAY[1, 72]) h",
    )  # fmt: skip
    start(scripts.plain, conversations={"retention_days": 0})
    until = time.monotonic() + 5
    while (left := run(conn, schema, "SELECT count(*) FROM {}.usage").fetchone()[0]) != 1:
        assert time.monotonic() < until, left
        time.sleep(0.05)


def test_an_older_database_keeps_its_conversations(
    start: Start, conn: psycopg.Connection, schema: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = migrate.shipped()
    with monkeypatch.context() as patch:
        patch.setattr(migrate, "shipped", lambda: files[:1])
        migrate.migrate(conn, schema)
    run(
        conn,
        schema,
        "INSERT INTO {}.conversations (id, principal) VALUES ('conv_old', 'local:alice')",
    )
    svc = start(scripts.plain)
    assert ask(svc, conversation="conv_old").conversation.id == "conv_old"


def test_quotas_do_not_change_the_config_hash() -> None:
    limited = configuration("http://core", quotas={"principal": {"turns_per_day": 5}})
    assert limited.config_hash == configuration("http://core").config_hash
