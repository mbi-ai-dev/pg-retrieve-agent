"""Traces and metrics through OpenTelemetry, logs on standard output (docs/spec.md section 12).

The exporters are configured by the standard OTEL_* variables, which the SDK reads
itself. A signal is exported only when an endpoint for it is set; otherwise nothing
leaves the process. Telemetry carries ids and numbers; content only when
telemetry.capture_content is on, which the callers check.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

import pg_retrieve_agent
from pg_retrieve_agent.config import Config

SERVICE_NAME = "pg-retrieve-agent"
INSTRUMENTATION = "pg_retrieve_agent"


def endpoint_set(signal: str, env: Mapping[str, str]) -> bool:
    """Whether an OTLP endpoint is configured for `signal` (traces or metrics)."""
    return bool(
        env.get(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT")
        or env.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    )


@dataclass
class Telemetry:
    """The providers of one service instance. `shutdown` flushes and stops exporters."""

    tracer_provider: TracerProvider
    meter_provider: MeterProvider
    capture_content: bool
    exporting: dict[str, bool] = field(default_factory=dict)

    @property
    def tracer(self) -> trace.Tracer:
        return self.tracer_provider.get_tracer(INSTRUMENTATION, pg_retrieve_agent.__version__)

    @property
    def meter(self) -> metrics.Meter:
        return self.meter_provider.get_meter(INSTRUMENTATION, pg_retrieve_agent.__version__)

    def shutdown(self) -> None:
        self.tracer_provider.shutdown()
        self.meter_provider.shutdown()


def setup_telemetry(
    config: Config,
    env: Mapping[str, str] | None = None,
    *,
    span_processors: list[SpanProcessor] | None = None,
    metric_readers: list[MetricReader] | None = None,
) -> Telemetry:
    """Build the providers. Extra processors and readers are for tests."""
    env = os.environ if env is None else env
    resource = Resource.create(
        {"service.name": env.get("OTEL_SERVICE_NAME", SERVICE_NAME)}
        | {"service.version": pg_retrieve_agent.__version__}
    )
    exporting = {s: endpoint_set(s, env) for s in ("traces", "metrics")}

    tracer_provider = TracerProvider(resource=resource)
    if exporting["traces"]:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    for proc in span_processors or []:
        tracer_provider.add_span_processor(proc)

    readers = list(metric_readers or [])
    exporting["metrics"] = exporting["metrics"] and config.telemetry.metrics
    if exporting["metrics"]:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        readers.append(PeriodicExportingMetricReader(OTLPMetricExporter()))
    meter_provider = MeterProvider(resource=resource, metric_readers=readers)

    return Telemetry(
        tracer_provider,
        meter_provider,
        config.telemetry.capture_content,
        exporting,
    )


# logs -------------------------------------------------------------------------

_STANDARD = set(vars(logging.makeLogRecord({}))) | {"color_message"}  # uvicorn's ANSI copy


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with the ids of the current span."""

    def __init__(self, *, messages: bool = False) -> None:
        super().__init__()
        self.messages = messages  # of exceptions, which may quote content

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid:
            out["trace_id"] = format(ctx.trace_id, "032x")
            out["span_id"] = format(ctx.span_id, "016x")
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                out[key] = value
        if record.exc_info:
            exc = record.exc_info[1]
            if self.messages or exc is None:
                out["exception"] = self.formatException(record.exc_info)
            else:
                out["exception"] = "".join(_stack(exc))
        return json.dumps(out, default=str, ensure_ascii=False)


def _stack(exc: BaseException, seen: set[int] | None = None) -> Iterator[str]:
    """An exception and what led to it: types, status codes and stacks, no messages.

    Each one once: those of the MCP library can refer to each other in a circle.
    """
    seen = set() if seen is None else seen
    seen.add(id(exc))
    cause = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    if cause is not None and id(cause) not in seen:
        yield from _stack(cause, seen)
        yield "\nwhich led to\n\n"
    yield from traceback.format_tb(exc.__traceback__)
    status = getattr(exc, "status_code", None)
    yield type(exc).__qualname__ + (f" (status {status})" if isinstance(status, int) else "") + "\n"
    if isinstance(exc, BaseExceptionGroup):
        for inner in exc.exceptions:
            if id(inner) not in seen:
                yield "\nwith\n\n"
                yield from _stack(inner, seen)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ctx = trace.get_current_span().get_span_context()
        trace_part = f" trace={ctx.trace_id:032x}" if ctx.is_valid else ""
        return f"{record.levelname:<7} {record.name}: {record.getMessage()}{trace_part}"


class _StdoutHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to whatever sys.stdout is at the time, not when the handler was made."""

    @property
    def stream(self) -> Any:
        return sys.stdout

    @stream.setter
    def stream(self, _: Any) -> None:
        pass


def setup_logging(config: Config) -> None:
    """Configure the root logger: one line per record on standard output."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_pg_retrieve_agent", False):
            root.removeHandler(handler)
    stream = _StdoutHandler()
    as_json = config.server.log_format == "json"
    stream.setFormatter(
        JsonFormatter(messages=config.telemetry.capture_content) if as_json else TextFormatter()
    )
    stream._pg_retrieve_agent = True  # type: ignore[attr-defined]
    root.addHandler(stream)
    # libraries write whole messages at `debug`, and a line per request at `info`
    level = logging.getLevelNamesMapping()[config.server.log_level.upper()]
    root.setLevel(max(level, logging.WARNING))
    logging.getLogger("pg_retrieve_agent").setLevel(level)
    logging.getLogger("uvicorn").setLevel(max(level, logging.INFO))
