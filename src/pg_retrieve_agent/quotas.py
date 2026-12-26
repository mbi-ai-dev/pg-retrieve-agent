"""Turns and tokens per hour and day, of a principal and of the deployment (docs/spec.md 10)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, LiteralString

from psycopg import AsyncConnection

from pg_retrieve_agent.config import QuotaConfig, QuotasConfig
from pg_retrieve_agent.errors import ApiError

log = logging.getLogger("pg_retrieve_agent.quotas")

Conn = AsyncConnection[Any]

KEEP_HOURS = 48

_ADD: LiteralString = """
INSERT INTO usage AS u (hour, principal, turns, tokens)
VALUES (date_trunc('hour', now(), 'UTC'), %s, %s, %s)
ON CONFLICT (hour, principal)
DO UPDATE SET turns = u.turns + excluded.turns, tokens = u.tokens + excluded.tokens
"""

# 24 hours and not a day, which would follow the time zone of the session
_USED: LiteralString = """
WITH t AS (
    SELECT date_trunc('hour', now(), 'UTC') AS hour, date_trunc('day', now(), 'UTC') AS day
)
SELECT coalesce(sum(u.turns) FILTER (WHERE u.hour = t.hour), 0)::bigint,
       coalesce(sum(u.tokens) FILTER (WHERE u.hour = t.hour), 0)::bigint,
       ceil(extract(epoch FROM t.hour + interval '1 hour'))::bigint,
       coalesce(sum(u.turns), 0)::bigint,
       coalesce(sum(u.tokens), 0)::bigint,
       ceil(extract(epoch FROM t.day + interval '24 hours'))::bigint,
       extract(epoch FROM now())::float8
FROM t LEFT JOIN usage u
  ON u.hour >= t.day AND (%(principal)s::text IS NULL OR u.principal = %(principal)s)
GROUP BY t.hour, t.day
"""


@dataclass(frozen=True)
class Window:
    """What was used in the current hour or day, and what may be."""

    name: str
    turns: int
    tokens: int
    max_turns: int | None
    max_tokens: int | None
    resets_at: int
    now: float

    def exceeded(self) -> bool:
        """With the new turn already counted."""
        return (self.max_turns is not None and self.turns > self.max_turns) or (
            self.max_tokens is not None and self.tokens >= self.max_tokens
        )

    def report(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "max_turns": self.max_turns,
            "tokens": self.tokens,
            "max_tokens": self.max_tokens,
            "resets_at": self.resets_at,
        }


async def used(conn: Conn, quota: QuotaConfig, principal: str | None) -> list[Window]:
    """Of a principal, or of all when there is none."""
    row = await (await conn.execute(_USED, {"principal": principal})).fetchone()
    assert row is not None
    now = row[6]
    return [
        Window("hour", row[0], row[1], quota.turns_per_hour, quota.tokens_per_hour, row[2], now),
        Window("day", row[3], row[4], quota.turns_per_day, quota.tokens_per_day, row[5], now),
    ]


async def add(conn: Conn, principal: str, *, turns: int = 0, tokens: int = 0) -> None:
    await conn.execute(_ADD, (principal, turns, tokens))


async def admit(conn: Conn, quotas: QuotasConfig, principal: str) -> None:
    """Count a new turn, or refuse it. The caller's transaction then takes the count back.

    Turns that start at the same time wait here for each other, so that each sees the ones
    before: those of a principal at their row, all of them at the lock.
    """
    if quotas.deployment.limited:
        await conn.execute(
            "SELECT pg_advisory_xact_lock("
            "hashtextextended('pg_retrieve_agent.quotas:' || current_schema(), 0))"
        )
    await add(conn, principal, turns=1)
    for quota, who, whose in (
        (quotas.principal, principal, "your limit"),
        (quotas.deployment, None, "the limit of this service"),
    ):
        if not quota.limited:
            continue
        # the day last: when both are used up, it is the one to wait for
        full = [w for w in await used(conn, quota, who) if w.exceeded()]
        if full:
            wait = max(1, int(full[-1].resets_at - full[-1].now) + 1)
            scope = "deployment" if who is None else "principal"
            log.info("quota reached", extra={"scope": scope, "window": full[-1].name})
            raise ApiError(
                429,
                "rate_limit_exceeded",
                f"{whose} for this {full[-1].name} is reached; try again in {_span(wait)}",
                headers={"Retry-After": str(wait)},
            )


def _span(seconds: int) -> str:
    minutes = -(-seconds // 60)
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60} min"


async def expire(conn: Conn) -> None:
    await conn.execute(
        "DELETE FROM usage WHERE hour < now() - make_interval(hours => %s)", (KEEP_HOURS,)
    )
