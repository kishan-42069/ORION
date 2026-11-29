"""OpenTelemetry tracing and structured logging for ORION.

Wraps every major subsystem event in named spans. When no OTLP endpoint
is configured the tracer falls back to a no-op exporter — zero overhead
for pure-local runs.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Any, AsyncGenerator, Generator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import NonRecordingSpan, Span, Status, StatusCode

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_tracer: trace.Tracer | None = None


def configure_telemetry(
    service_name: str = "orion",
    export_endpoint: str | None = None,
    console: bool = False,
) -> None:
    """Initialise the global tracer provider.

    Args:
        service_name:     Service name attribute attached to all spans.
        export_endpoint:  Optional OTLP gRPC endpoint (e.g. 'localhost:4317').
                          When None, a no-op exporter is used.
        console:          When True, also export spans to stdout (useful for debugging).
    """
    global _tracer

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if export_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            exporter = OTLPSpanExporter(endpoint=export_endpoint, insecure=True)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("OTLP tracing configured: endpoint=%s", export_endpoint)
        except ImportError:
            logger.warning("OTLP exporter not installed; falling back to no-op tracing.")

    if console:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(service_name)


def get_tracer() -> trace.Tracer:
    """Return the configured tracer, initialising a no-op one if needed."""
    global _tracer
    if _tracer is None:
        configure_telemetry()
    return _tracer  # type: ignore[return-value]


@contextmanager
def trace_phase(
    name: str,
    task_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Generator[Span, None, None]:
    """Synchronous context manager that wraps a code block in a named span."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if task_id:
            span.set_attribute("orion.task_id", task_id)
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, str(v))
        try:
            yield span
        except Exception as exc:
            record_exception(span, exc)
            raise


@asynccontextmanager
async def async_trace_phase(
    name: str,
    task_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> AsyncGenerator[Span, None]:
    """Async context manager that wraps an async block in a named span."""
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as span:
        if task_id:
            span.set_attribute("orion.task_id", task_id)
        if attributes:
            for k, v in attributes.items():
                span.set_attribute(k, str(v))
        try:
            yield span
        except Exception as exc:
            record_exception(span, exc)
            raise


def record_node_result(
    span: Span,
    prompt_tokens: int,
    completion_tokens: int,
    node_type: str | None = None,
    status: str | None = None,
) -> None:
    """Attach node execution attributes to a span."""
    if isinstance(span, NonRecordingSpan):
        return
    span.set_attribute("orion.prompt_tokens", prompt_tokens)
    span.set_attribute("orion.completion_tokens", completion_tokens)
    if node_type:
        span.set_attribute("orion.node_type", node_type)
    if status:
        span.set_attribute("orion.node_status", status)
    span.set_status(Status(StatusCode.OK))


def record_exception(span: Span, exc: Exception) -> None:
    """Record exception details on a span without swallowing it."""
    if isinstance(span, NonRecordingSpan):
        return
    span.record_exception(exc)
    span.set_status(Status(StatusCode.ERROR, str(exc)))
