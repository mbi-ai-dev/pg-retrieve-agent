"""What reaches the logs (docs/spec.md 12)."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator

import pytest
from conftest import configuration

from pg_retrieve_agent.telemetry import JsonFormatter, setup_logging

TEXT = "the secret plans"
NAMES = (None, "pg_retrieve_agent", "uvicorn")


@pytest.fixture
def loggers() -> Iterator[None]:
    root = logging.getLogger()
    before = [(logging.getLogger(n), logging.getLogger(n).level) for n in NAMES]
    handlers = list(root.handlers)
    yield
    root.handlers[:] = handlers
    for logger, level in before:
        logger.setLevel(level)


class EndpointError(Exception):
    status_code = 400


def failure() -> logging.LogRecord:
    try:
        try:
            raise EndpointError(TEXT)
        except EndpointError as exc:
            raise ExceptionGroup(TEXT, [ValueError(TEXT)]) from exc
    except ExceptionGroup:
        info = sys.exc_info()
    return logging.LogRecord("x", logging.WARNING, "f", 1, "turn failed", None, info)


def test_exceptions_are_logged_without_their_messages() -> None:
    text = json.loads(JsonFormatter().format(failure()))["exception"]
    assert TEXT not in text
    for part in ("EndpointError (status 400)", "ExceptionGroup", "ValueError", "test_telemetry.py"):
        assert part in text
    assert f"ValueError: {TEXT}" in JsonFormatter(messages=True).format(failure())


@pytest.mark.parametrize("level", ["debug", "info", "error"])
def test_libraries_log_only_warnings(
    level: str, loggers: None, capsys: pytest.CaptureFixture[str]
) -> None:
    setup_logging(configuration("http://core", server={"log_level": level}))
    for name in ("mcp.client.streamable_http", "httpx2", "openai", "pg_retrieve_agent.turn"):
        logging.getLogger(name).debug("debug of %s", name)
        logging.getLogger(name).info("info of %s", name)
        logging.getLogger(name).warning("warning of %s", name)
    logged = {json.loads(line)["message"] for line in capsys.readouterr().out.splitlines()}
    own = {f"{at} of pg_retrieve_agent.turn" for at in ("debug", "info", "warning")}
    if level == "debug":
        assert own <= logged
    others = {m for m in logged if "pg_retrieve_agent" not in m}
    assert all(m.startswith("warning") for m in others)
    assert bool(others) == (level != "error")


def test_exceptions_that_refer_to_each_other() -> None:
    """The MCP library raises such ones; following them must end."""
    first, second = ValueError("one"), ExceptionGroup("two", [KeyError("three")])
    first.__cause__, second.__cause__ = second, first
    record = logging.LogRecord("x", logging.WARNING, "", 0, "failed", None, None)
    record.exc_info = (ValueError, first, None)
    out = json.loads(JsonFormatter().format(record))["exception"]
    assert [out.count(n) for n in ("ValueError", "ExceptionGroup", "KeyError")] == [1, 1, 1]
