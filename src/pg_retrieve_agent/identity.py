"""Who is calling: the core's answer to `/v1/me` for the caller's own token (docs/spec.md 4)."""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import httpx2
from opentelemetry.propagate import inject

from pg_retrieve_agent.config import AuthConfig, CoreConfig
from pg_retrieve_agent.errors import ApiError


@dataclass(frozen=True)
class Caller:
    principal: str
    groups: frozenset[str]
    token: str = field(repr=False)


def _unauthenticated(sent: bool) -> ApiError:
    challenge = 'Bearer error="invalid_token"' if sent else "Bearer"
    return ApiError(
        401, "invalid_api_key", "a valid bearer token is required",
        headers={"WWW-Authenticate": challenge},
    )  # fmt: skip


class Identity:
    """Asks the core and remembers its answer briefly, under a hash of the token."""

    def __init__(
        self, core: CoreConfig, auth: AuthConfig, client: httpx2.AsyncClient | None = None
    ) -> None:
        self.core = core
        self.auth = auth
        self.client = client or httpx2.AsyncClient(timeout=core.timeout_seconds)
        self._seen: OrderedDict[bytes, tuple[float, str, frozenset[str]]] = OrderedDict()

    async def close(self) -> None:
        await self.client.aclose()

    async def caller(self, authorization: str | None) -> Caller:
        scheme, _, token = (authorization or "").partition(" ")
        token = token.strip()
        if scheme.lower() != "bearer" or not token:
            raise _unauthenticated(sent=False)
        key = hashlib.sha256(token.encode()).digest()
        known = self._seen.get(key)
        if known and known[0] > time.monotonic():
            return Caller(known[1], known[2], token)
        self._seen.pop(key, None)
        principal, groups = await self._ask(token)
        if self.auth.cache_seconds and self.auth.cache_size:
            self._seen[key] = (time.monotonic() + self.auth.cache_seconds, principal, groups)
            while len(self._seen) > self.auth.cache_size:
                self._seen.popitem(last=False)
        return Caller(principal, groups, token)

    async def _ask(self, token: str) -> tuple[str, frozenset[str]]:
        headers = {"Authorization": f"Bearer {token}"}
        inject(headers)
        unavailable = ApiError(
            503, "core_unavailable", "the document service is not available",
            headers={"Retry-After": "30"},
        )  # fmt: skip
        try:
            r = await self.client.get(self.core.me_url, headers=headers)
        except httpx2.HTTPError as exc:
            raise unavailable from exc
        if r.status_code == 401:
            raise _unauthenticated(sent=True)
        if r.status_code != 200:
            raise unavailable
        try:
            me = r.json()
            return str(me["subject"]), frozenset(str(g["name"]) for g in me["groups"])
        except (ValueError, KeyError, TypeError) as exc:
            raise unavailable from exc
