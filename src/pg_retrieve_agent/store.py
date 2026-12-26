"""Conversations in PostgreSQL (docs/spec.md 7.1). Everything is looked up by owner."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, LiteralString

import psycopg
from psycopg import AsyncConnection
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from pg_retrieve_agent import quotas
from pg_retrieve_agent.citations import SourceBook
from pg_retrieve_agent.config import QuotasConfig
from pg_retrieve_agent.errors import ApiError, not_found
from pg_retrieve_agent.text import clean

log = logging.getLogger("pg_retrieve_agent.store")

GRACE_S = 60
"""A turn still `in_progress` this long after its time limit was lost with its replica."""

STORE_TIMEOUT_S = 5.0
"""To get a connection for storing a turn; its reader waits for the last event."""
STORE_AGAIN_S = (0.5, 1.0)
"""Pauses before storing a turn is tried again."""
RELEASE_EVERY_S = 5.0

_UNREACHABLE = (psycopg.OperationalError, psycopg.InterfaceError)

Conn = AsyncConnection[Any]


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(16)}"


@dataclass
class Turn:
    """Where a new turn stands: its conversation, what came before, and its sources."""

    book: SourceBook
    conversation_id: str | None = None
    previous_id: str | None = None
    messages: list[Any] = field(default_factory=list)


# the chain of turns that ends with a response; an earlier branch is not part of it
_CHAIN: LiteralString = """
WITH RECURSIVE chain AS (
    SELECT r.* FROM responses r WHERE r.id = %(last)s
    UNION ALL
    SELECT r.* FROM responses r JOIN chain c ON r.id = c.previous_id
)
"""


class Store:
    def __init__(
        self, pool: AsyncConnectionPool[Conn], turn_seconds: float, limits: QuotasConfig
    ) -> None:
        self.pool = pool
        self.quotas = limits
        self.stale_after = turn_seconds + GRACE_S

    # turns -------------------------------------------------------------------------

    async def begin(
        self,
        principal: str,
        response: dict[str, Any],
        *,
        input_items: list[dict[str, Any]],
        conversation_id: str | None,
        previous_id: str | None,
        title: str,
        links: Sequence[str],
        config_hash: str,
        trace_id: str | None,
        store: bool,
    ) -> Turn:
        """Load what the turn continues, count it and, when stored, record it as in progress."""
        async with self.pool.connection() as conn:
            if previous_id is not None:
                conversation_id = await self._conversation_of(conn, principal, previous_id)
            turn = Turn(SourceBook(links), conversation_id, previous_id)
            if conversation_id is not None:
                await self._continue(conn, principal, turn)
            elif store:
                turn.conversation_id = new_id("conv")
                await conn.execute(
                    "INSERT INTO conversations (id, principal, metadata) VALUES (%s, %s, %s)",
                    (turn.conversation_id, principal, Jsonb({"title": title})),
                )
            if turn.conversation_id is not None:
                response["conversation"] = {"id": turn.conversation_id}
            response["previous_response_id"] = turn.previous_id
            if store:
                await conn.execute(
                    "INSERT INTO responses (id, conversation_id, previous_id, status, body,"
                    " input, config_hash, trace_id) VALUES (%s, %s, %s, 'in_progress', %s, %s,"
                    " %s, %s)",
                    (
                        response["id"], turn.conversation_id, turn.previous_id, Jsonb(response),
                        Jsonb(input_items), config_hash, trace_id,
                    ),
                )  # fmt: skip
                await conn.execute(
                    "UPDATE conversations SET updated_at = now(),"
                    " metadata = jsonb_build_object('title', %s::text) || metadata WHERE id = %s",
                    (title, turn.conversation_id),
                )
            # last, since others wait for it until the end of the transaction
            await quotas.admit(conn, self.quotas, principal)
        return turn

    async def _conversation_of(self, conn: Conn, principal: str, response_id: str) -> str:
        cur = await conn.execute(
            "SELECT c.id FROM responses r JOIN conversations c ON c.id = r.conversation_id"
            " WHERE r.id = %s AND c.principal = %s",
            (response_id, principal),
        )
        row = await cur.fetchone()
        if row is None:
            raise not_found("previous response")
        return str(row[0])

    async def _continue(self, conn: Conn, principal: str, turn: Turn) -> None:
        cur = await conn.execute(  # the lock makes concurrent turns see each other
            "SELECT next_handle FROM conversations WHERE id = %s AND principal = %s FOR UPDATE",
            (turn.conversation_id, principal),
        )
        row = await cur.fetchone()
        if row is None:
            raise not_found("conversation")
        turn.book.next_handle = int(row[0])
        await conn.execute(
            "UPDATE responses SET status = 'failed',"
            ' body = body || \'{"status": "failed"}\' WHERE conversation_id = %s'
            " AND status = 'in_progress' AND created_at < now() - make_interval(secs => %s)",
            (turn.conversation_id, self.stale_after),
        )
        cur = await conn.execute(
            "SELECT id, status FROM responses WHERE conversation_id = %s"
            " ORDER BY status = 'in_progress' DESC, seq DESC LIMIT 1",
            (turn.conversation_id,),
        )
        last = await cur.fetchone()
        if last is not None and last[1] == "in_progress":
            raise ApiError(409, "conversation_busy", "another turn of this conversation is running")
        if turn.previous_id is None and last is not None:
            turn.previous_id = str(last[0])
        cur = await conn.execute(
            _CHAIN + "SELECT messages FROM chain ORDER BY seq", {"last": turn.previous_id}
        )
        turn.messages = [m for (messages,) in await cur.fetchall() for m in messages]
        cur = await conn.execute(
            "SELECT handle, key, data FROM sources WHERE conversation_id = %s ORDER BY handle",
            (turn.conversation_id,),
        )
        for handle, key, data in await cur.fetchall():
            turn.book.load(handle, key, data)

    async def record(self, turn: Turn, response: dict[str, Any], messages: list[Any]) -> bool:
        """Record the end of a turn, with more than one try. False when it could not be stored."""
        return await _again("turn", lambda: self.finish(turn, response, messages))

    async def spend(self, principal: str, tokens: int) -> bool:
        """Count the tokens of a turn, like `record`."""

        async def add() -> None:
            async with self.pool.connection(timeout=STORE_TIMEOUT_S) as conn:
                await quotas.add(conn, principal, tokens=tokens)

        return await _again("usage", add)

    async def usage(self, principal: str) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            windows = await quotas.used(conn, self.quotas.principal, principal)
        return {w.name: w.report() for w in windows}

    async def release(self, response_id: str) -> None:
        """Mark a turn that could not be stored as failed, so that its conversation is free."""
        until = time.monotonic() + self.stale_after  # then the next turn does it
        while time.monotonic() < until:
            try:
                async with self.pool.connection(timeout=STORE_TIMEOUT_S) as conn:
                    await conn.execute(
                        "UPDATE responses SET status = 'failed',"
                        ' body = body || \'{"status": "failed"}\''
                        " WHERE id = %s AND status = 'in_progress'",
                        (response_id,),
                    )
                return
            except _UNREACHABLE:
                await asyncio.sleep(RELEASE_EVERY_S)

    async def finish(self, turn: Turn, response: dict[str, Any], messages: list[Any]) -> None:
        """Nothing happens when the turn was deleted or given up meanwhile, or is stored."""
        async with self.pool.connection(timeout=STORE_TIMEOUT_S) as conn:
            await conn.execute(  # the lock `begin` takes, and in the same order
                "SELECT 1 FROM conversations WHERE id = %s FOR UPDATE", (turn.conversation_id,)
            )
            cur = await conn.execute(
                "UPDATE responses SET status = %s, body = %s, messages = %s"
                " WHERE id = %s AND status = 'in_progress'",
                (response["status"], _json(response), _json(messages), response["id"]),
            )
            if not cur.rowcount:
                return
            await conn.execute(
                "UPDATE conversations SET updated_at = now(), next_handle = %s WHERE id = %s",
                (turn.book.next_handle, turn.conversation_id),
            )
            if turn.book.new:
                async with conn.cursor() as many:
                    await many.executemany(
                        "INSERT INTO sources (conversation_id, handle, key, data)"
                        " VALUES (%s, %s, %s, %s)",
                        [
                            (turn.conversation_id, h, clean(key), _json(turn.book.items[h]))
                            for key, h in turn.book.keys.items()
                            if h in set(turn.book.new)
                        ],
                    )

    # responses ---------------------------------------------------------------------

    async def response(self, principal: str, response_id: str) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT r.body FROM responses r JOIN conversations c ON c.id = r.conversation_id"
                " WHERE r.id = %s AND c.principal = %s",
                (response_id, principal),
            )
            row = await cur.fetchone()
        if row is None:
            raise not_found("response")
        body: dict[str, Any] = row[0]
        return body

    async def delete_response(self, principal: str, response_id: str) -> None:
        async with self.pool.connection() as conn:
            conversation = await self._conversation_of(conn, principal, response_id)
            await conn.execute(
                "SELECT 1 FROM conversations WHERE id = %s FOR UPDATE", (conversation,)
            )
            cur = await conn.execute(  # the running turn holds the conversation
                "SELECT 1 FROM responses WHERE id = %s AND status = 'in_progress'"
                " AND created_at >= now() - make_interval(secs => %s)",
                (response_id, self.stale_after),
            )
            if await cur.fetchone():
                raise ApiError(409, "conversation_busy", "this turn is still running")
            # what followed now follows the turn before
            await conn.execute(
                "UPDATE responses SET previous_id ="
                " (SELECT previous_id FROM responses WHERE id = %(id)s) WHERE previous_id = %(id)s",
                {"id": response_id},
            )
            await conn.execute("DELETE FROM responses WHERE id = %s", (response_id,))

    # conversations -------------------------------------------------------------------

    async def create(self, principal: str, metadata: dict[str, str]) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "INSERT INTO conversations (id, principal, metadata) VALUES (%s, %s, %s)"
                " RETURNING id, metadata, created_at, updated_at",
                (new_id("conv"), principal, Jsonb(metadata)),
            )
            return _conversation(await cur.fetchone(), "conversation")

    async def conversation(self, principal: str, conversation_id: str) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id, metadata, created_at, updated_at FROM conversations"
                " WHERE id = %s AND principal = %s",
                (conversation_id, principal),
            )
            return _conversation(await cur.fetchone(), "conversation")

    async def update(
        self, principal: str, conversation_id: str, metadata: dict[str, str]
    ) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "UPDATE conversations SET metadata = %s WHERE id = %s AND principal = %s"
                " RETURNING id, metadata, created_at, updated_at",
                (Jsonb(metadata), conversation_id, principal),
            )
            return _conversation(await cur.fetchone(), "conversation")

    async def delete(self, principal: str, conversation_id: str) -> None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM conversations WHERE id = %s AND principal = %s",
                (conversation_id, principal),
            )
            if not cur.rowcount:
                raise not_found("conversation")

    async def conversations(self, principal: str, limit: int, after: str | None) -> dict[str, Any]:
        """The caller's conversations, the last used first."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id, metadata, created_at, updated_at FROM conversations"
                " WHERE principal = %(p)s AND (%(after)s::text IS NULL OR (updated_at, id) <"
                " (SELECT updated_at, id FROM conversations WHERE id = %(after)s"
                " AND principal = %(p)s)) ORDER BY updated_at DESC, id DESC LIMIT %(n)s",
                {"p": principal, "after": after, "n": limit + 1},
            )
            rows = await cur.fetchall()
        return page([_conversation(r, "conversation") for r in rows], limit)

    async def items(
        self, principal: str, conversation_id: str, *, limit: int, after: str | None, order: str
    ) -> dict[str, Any]:
        """Input and output items along the newest branch."""
        await self.conversation(principal, conversation_id)
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT id FROM responses WHERE conversation_id = %s ORDER BY seq DESC LIMIT 1",
                (conversation_id,),
            )
            last = await cur.fetchone()
            cur = await conn.execute(
                _CHAIN + "SELECT input, body -> 'output' FROM chain ORDER BY seq",
                {"last": last[0] if last else None},
            )
            items = [i for given, out in await cur.fetchall() for i in (*given, *(out or []))]
        if order == "desc":
            items.reverse()
        if after is not None:
            at = next((n for n, i in enumerate(items) if i["id"] == after), None)
            if at is None:
                raise not_found("item")
            items = items[at + 1 :]
        return page(items[: limit + 1], limit)

    async def expire(self, days: int) -> int:
        """Delete old counts, and conversations unused for `days`, unless that is 0."""
        async with self.pool.connection() as conn:
            await quotas.expire(conn)
            if not days:
                return 0
            cur = await conn.execute(
                "DELETE FROM conversations WHERE updated_at < now() - make_interval(days => %s)",
                (days,),
            )
            return cur.rowcount


async def _again(what: str, work: Callable[[], Awaitable[None]]) -> bool:
    for pause in (*STORE_AGAIN_S, None):
        try:
            await work()
            return True
        except _UNREACHABLE as exc:
            log.warning(f"{what} not stored yet", extra={"error": type(exc).__name__})
            if pause is not None:
                await asyncio.sleep(pause)
        except Exception:
            log.exception(f"{what} not stored")
            break
    return False


def _json(value: Any) -> Jsonb:
    return Jsonb(clean(value))


def page(items: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    """OpenAI's list object; `items` holds one more than `limit` when there is more."""
    data = items[:limit]
    return {
        "object": "list",
        "data": data,
        "first_id": data[0]["id"] if data else None,
        "last_id": data[-1]["id"] if data else None,
        "has_more": len(items) > limit,
    }


def _conversation(row: Any, what: str) -> dict[str, Any]:
    if row is None:
        raise not_found(what)
    created: datetime = row[2]
    updated: datetime = row[3]
    return {
        "id": row[0],
        "object": "conversation",
        "created_at": int(created.timestamp()),
        "metadata": row[1],
        "pg_retrieve": {"updated_at": int(updated.timestamp())},
    }
