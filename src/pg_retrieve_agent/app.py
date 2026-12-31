"""The HTTP service: application factory, lifecycle, health."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.propagate import extract
from opentelemetry.trace import SpanKind, Status, StatusCode
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic_ai.models import Model
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from starlette.types import ASGIApp, Message, Receive, Scope, Send

import pg_retrieve_agent
from pg_retrieve_agent import errors, migrate
from pg_retrieve_agent.api import Service, router
from pg_retrieve_agent.config import Config, read_secret
from pg_retrieve_agent.identity import Identity
from pg_retrieve_agent.store import Store
from pg_retrieve_agent.telemetry import Telemetry, setup_logging, setup_telemetry

log = logging.getLogger("pg_retrieve_agent.app")
access_log = logging.getLogger("pg_retrieve_agent.access")

POOL_TIMEOUT_S = 10.0  # then the client gets a 503
STORING_S = 8.0  # at shutdown, for turns that are being stored
READY_TIMEOUT_S = 2.0
EXPIRE_EVERY_S = 3600.0
TRACE_HEADER = b"x-trace-id"


def build_models(config: Config, env: Mapping[str, str] | None = None) -> dict[str, Model]:
    providers = {
        name: OpenAIProvider(
            base_url=e.base_url,
            api_key=read_secret(e.api_key_secret, env) if e.api_key_secret else "none",
        )
        for name, e in config.models.endpoints.items()
    }
    out: dict[str, Model] = {}
    for name, spec in config.models.chat.items():
        settings = OpenAIChatModelSettings(timeout=spec.timeout_seconds)
        if spec.temperature is not None:
            settings["temperature"] = spec.temperature
        if spec.extra_body:
            settings["extra_body"] = spec.extra_body
        out[name] = OpenAIChatModel(
            spec.model, provider=providers[spec.endpoint], settings=settings
        )
    return out


def create_app(
    config: Config,
    *,
    conninfo: str = "",
    telemetry: Telemetry | None = None,
    models: dict[str, Model] | None = None,
) -> FastAPI:
    """Build the application. `conninfo` empty means the libpq variables.

    `models` replaces the chat models built from the configuration (tests).
    """
    tel = telemetry or setup_telemetry(config)
    chat = models if models is not None else build_models(config)
    for server in config.servers.values():  # a missing secret stops the service here
        if server.token_secret:
            read_secret(server.token_secret)
    if config.core.agent_token_secret:
        read_secret(config.core.agent_token_secret)
    instrumentation = InstrumentationSettings(
        tracer_provider=tel.tracer_provider,
        meter_provider=tel.meter_provider,
        include_content=tel.capture_content,
    )

    shortened = tel.meter.create_counter(
        "pg_retrieve_agent.guard.shortened", description="copied passages that were cut"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(config)
        await asyncio.to_thread(_prepare_schema, config, conninfo)
        pool = AsyncConnectionPool(
            conninfo,
            min_size=config.database.pool_min,
            max_size=config.database.pool_max,
            kwargs={"options": _session_options(config)},
            timeout=POOL_TIMEOUT_S,
            check=AsyncConnectionPool.check_connection,  # a restart leaves dead ones behind
            open=False,
        )
        await pool.open(wait=False)
        store = Store(pool, config.limits.turn_seconds, config.quotas)
        svc = Service(
            config, Identity(config.core, config.auth), store, chat, instrumentation, shortened
        )
        app.state.service = svc
        expiry = asyncio.create_task(_expire(store, config.conversations.retention_days))
        log.info("started", extra={"version": pg_retrieve_agent.__version__})
        try:
            yield
        finally:
            expiry.cancel()
            running = list(svc.running)
            for task in running:  # they record what they have
                task.cancel()
            await asyncio.gather(expiry, *running, return_exceptions=True)
            if svc.storing:
                _, late = await asyncio.wait(svc.storing, timeout=STORING_S)
                for task in late:
                    task.cancel()
            await svc.identity.close()
            await pool.close()
            if telemetry is None:
                tel.shutdown()

    app = FastAPI(
        title="pg-retrieve-agent",
        version=pg_retrieve_agent.__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(TraceMiddleware, tracer=tel.tracer)
    errors.install(app)
    app.include_router(router, prefix=f"{config.server.path_prefix}/v1")

    @app.exception_handler(RequestValidationError)
    async def bad_query(_: Request, exc: RequestValidationError) -> JSONResponse:
        err = exc.errors()[0]
        param = str(err["loc"][-1])
        return JSONResponse(errors.body(400, "invalid_value", err["msg"], param), 400)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request) -> JSONResponse:
        state = await _database_state(request.app.state.service.store.pool)
        return JSONResponse(
            {"status": "ok" if state == "ok" else "unavailable", "database": state},
            200 if state == "ok" else 503,
        )

    return app


def _session_options(config: Config) -> str:
    # the schema name is validated by the configuration
    timeout = config.database.statement_timeout_ms
    return f"-c search_path={config.database.schema_} -c statement_timeout={timeout}"


def _prepare_schema(config: Config, conninfo: str) -> None:
    """Apply or check migrations at start-up, as database.migrate says."""
    schema = config.database.schema_
    with psycopg.connect(conninfo, autocommit=True) as conn:
        if config.database.migrate == "auto":
            for m in migrate.migrate(conn, schema):
                log.info("migration applied", extra={"migration": m.version})
            return
        state = migrate.status(conn, schema)
        if not state.current:
            pending = [m.version for m in state.pending]
            raise RuntimeError(
                f"pending migrations {pending}; run `pg-retrieve-agent migrate` "
                "(database.migrate is check)"
            )


async def _database_state(pool: AsyncConnectionPool) -> str:
    try:
        async with pool.connection(timeout=READY_TIMEOUT_S) as conn:
            await conn.execute("SELECT 1 FROM conversations LIMIT 1")
    except (PoolTimeout, psycopg.Error) as exc:
        log.warning("database not ready", extra={"error": type(exc).__name__})
        return "unavailable"
    return "ok"


async def _expire(store: Store, days: int) -> None:
    """Delete old counts, and conversations unused for longer than the retention time."""
    while True:
        try:
            if gone := await store.expire(days):
                log.info("conversations expired", extra={"count": gone})
        except (PoolTimeout, psycopg.Error) as exc:
            log.warning("expiry failed", extra={"error": type(exc).__name__})
        await asyncio.sleep(EXPIRE_EVERY_S)


class TraceMiddleware:
    """Continue or start a trace per request, return its id, and log one access line.

    Records the route template, method, status and duration; no bodies and no query
    strings, which may hold content.
    """

    def __init__(self, app: ASGIApp, tracer: trace.Tracer) -> None:
        self.app = app
        self.tracer = tracer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        parent = extract(headers)
        method = scope["method"]
        start = time.perf_counter()
        status = 500
        token = otel_context.attach(parent)
        try:
            with self.tracer.start_as_current_span(
                f"{method}",
                kind=SpanKind.SERVER,
                attributes={"http.request.method": method},
            ) as span:
                trace_id = format(span.get_span_context().trace_id, "032x").encode()

                async def send_with_id(message: Message) -> None:
                    nonlocal status
                    if message["type"] == "http.response.start":
                        status = message["status"]
                        message.setdefault("headers", [])
                        message["headers"] = [*message["headers"], (TRACE_HEADER, trace_id)]
                    await send(message)

                try:
                    await self.app(scope, receive, send_with_id)
                finally:
                    template = _template(scope)
                    span.update_name(f"{method} {template}")
                    span.set_attribute("http.route", template)
                    span.set_attribute("http.response.status_code", status)
                    if status >= 500:
                        span.set_status(Status(StatusCode.ERROR))
                    access_log.info(
                        "request",
                        extra={
                            "method": method,
                            "route": template,
                            "status": status,
                            "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                        },
                    )
        finally:
            otel_context.detach(token)


def _template(scope: Scope) -> str:
    """The matched route with its prefix, ids replaced by their names."""
    if scope.get("route") is None:
        return "unmatched"
    path = str(scope["path"])
    for name, value in scope.get("path_params", {}).items():
        path = path.replace(f"/{value}", f"/{{{name}}}", 1)
    return path
