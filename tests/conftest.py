"""Fixtures: a disposable PostgreSQL, a fake core and the service with a scripted model.

The database comes only from PGA_TEST_DSN, which must set every connection parameter, so
the libpq variables of a developer's shell are never used. `scripts/test-db.sh` starts a
suitable container. Without it the database tests are skipped, unless
PGA_TEST_REQUIRE_DB is set (CI), where they fail.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack
from typing import Any

import psycopg
import pytest
from fake_core import FakeCore, serve
from fake_servers import FakeServer, arxiv, source_code
from openai import OpenAI
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from psycopg import sql
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from pg_retrieve_agent.app import create_app
from pg_retrieve_agent.config import Config
from pg_retrieve_agent.telemetry import setup_telemetry

REQUIRED_KEYS = ("host", "port", "user", "dbname", "sslmode")
Script = Callable[[list[ModelMessage], AgentInfo], AsyncIterator[Any]]


@pytest.fixture(scope="session")
def test_dsn() -> str:
    dsn = os.environ.get("PGA_TEST_DSN")
    if not dsn:
        if os.environ.get("PGA_TEST_REQUIRE_DB"):
            pytest.fail("PGA_TEST_REQUIRE_DB is set but PGA_TEST_DSN is not")
        pytest.skip("no test database: set PGA_TEST_DSN (see scripts/test-db.sh)")
    missing = [k for k in REQUIRED_KEYS if k not in psycopg.conninfo.conninfo_to_dict(dsn)]
    if missing:
        pytest.fail(f"PGA_TEST_DSN must set {', '.join(missing)} explicitly")
    return dsn


@pytest.fixture
def conn(test_dsn: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(test_dsn, autocommit=True) as c:
        yield c


@pytest.fixture
def schema(conn: psycopg.Connection) -> Iterator[str]:
    """A fresh schema name, dropped after the test."""
    name = f"t_{uuid.uuid4().hex[:12]}"
    yield name
    conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(name)))


@pytest.fixture
def core() -> Iterator[FakeCore]:
    fake = FakeCore()
    with serve(fake.app()) as url:
        fake.url = url
        yield fake


@pytest.fixture
def source() -> Iterator[FakeServer]:
    fake, app = source_code()
    with serve(app) as fake.url:
        yield fake


@pytest.fixture
def papers() -> Iterator[FakeServer]:
    fake, app = arxiv()
    with serve(app) as fake.url:
        yield fake


def configuration(core_url: str, schema: str = "agent", **sections: Any) -> Config:
    data: dict[str, Any] = {
        "core": {"url": core_url},
        "database": {"schema": schema},
        "server": {"path_prefix": "/agent"},
        "models": {
            "endpoints": {"main": {"base_url": "http://127.0.0.1:9/v1"}},
            "chat": {"large": {"endpoint": "main", "model": "scripted"}},
        },
        "agents": {
            "widgets": {"title": "Widgets", "model": "large", "collections": ["papers/*"]},
            "staff-only": {"model": "large", "groups": ["staff"]},
        },
    }
    for name, values in sections.items():
        data[name] = {**data.get(name, {}), **values}
    return Config.model_validate(data)


class Running:
    """A running service."""

    def __init__(
        self, url: str, spans: InMemorySpanExporter, metrics: InMemoryMetricReader
    ) -> None:
        self.url = url
        self.spans = spans
        self.metrics = metrics

    def client(self, user: str = "alice") -> OpenAI:
        return OpenAI(base_url=f"{self.url}/agent/v1", api_key=f"{user}-token", max_retries=0)


Start = Callable[..., Running]


@pytest.fixture
def start(core: FakeCore, schema: str, test_dsn: str) -> Iterator[Start]:
    """Starts the service with a scripted model and extra configuration sections."""
    with ExitStack() as stack:

        def run(script: Script, **sections: Any) -> Running:
            config = configuration(core.url, schema, **sections)
            spans = InMemorySpanExporter()
            metrics = InMemoryMetricReader()
            tel = setup_telemetry(
                config,
                {},
                span_processors=[SimpleSpanProcessor(spans)],
                metric_readers=[metrics],
            )
            model = FunctionModel(stream_function=script)
            app = create_app(config, conninfo=test_dsn, telemetry=tel, models={"large": model})
            return Running(stack.enter_context(serve(app)), spans, metrics)

        yield run
