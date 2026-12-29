"""OpenTelemetry for the demo: traces, metrics and logs, sent over OTLP to a collector (Grafana Alloy in production).

DEMO_TELEMETRY picks the exporter: otlp, console (prints everything, for trying it locally) or none. The default is otlp
when OTEL_EXPORTER_OTLP_ENDPOINT is set, and none otherwise. The SDK reads the standard settings itself:
OTEL_EXPORTER_OTLP_ENDPOINT and _HEADERS, OTEL_SERVICE_NAME, OTEL_RESOURCE_ATTRIBUTES (deployment.environment.name=prod,
for example), OTEL_METRIC_EXPORT_INTERVAL (milliseconds, default 60000) and OTEL_SDK_DISABLED.

Logs go two ways: one JSON line per event on stdout, with its trace ID, which Cloud Run keeps even if the collector is
down, and the same event over OTLP to Loki. Never put question or answer text in telemetry: visitors may type personal
details.
"""

import json
import logging
import os
import sys
import uuid
from datetime import UTC, datetime

# The stable HTTP names (http.server.request.duration, http.request.method). Set before FastAPI is instrumented.
os.environ.setdefault("OTEL_SEMCONV_STABILITY_OPT_IN", "http")

from opentelemetry import metrics, propagate, trace
from opentelemetry.context import Context
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.logging.handler import LoggingHandler
from opentelemetry.logs import set_logger_provider
from opentelemetry.propagators.textmap import TextMapPropagator
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor, ConsoleLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from opentelemetry.sdk.resources import OTELResourceDetector, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

SERVICE = "support-rag-demo"
EXPORTERS = ("otlp", "console", "none")
LOG = logging.getLogger("support_rag")
TRACER = trace.get_tracer("support_rag.demo")
METER = metrics.get_meter("support_rag.demo")

REQUESTS = METER.create_counter("rag.requests", unit="{request}", description="Questions asked, by outcome")
ANSWERS = METER.create_counter(
    "rag.answers", unit="{answer}", description="New answers, by whether they open with a gap and cite an article"
)
FEEDBACK = METER.create_counter("rag.feedback", unit="{rating}", description="Answers rated by visitors")
SPEND = METER.create_gauge("rag.spend.usd", unit="{USD}", description="Spent on new answers, today (UTC) and in all")
SPEND_CAP = METER.create_gauge("rag.spend_cap.usd", unit="{USD}", description="Where live answers pause")

# The HTTP instrumentation's default buckets stop at 10 seconds, and a typical answer takes 8 to 14.
HTTP_BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 7.5, 10, 15, 20, 30, 60]
VIEWS = [
    View(instrument_name="http.server.request.duration", aggregation=ExplicitBucketHistogramAggregation(HTTP_BUCKETS))
]

# Attributes that also go on the request's span, so a trace shows what happened without the logs.
SPAN_FIELDS = ("rag.outcome", "rag.cost_usd", "rag.opens_with_gap", "rag.cited_count", "rag.safety.verdict",
               "rag.follow_up", "error.type")
# What a rating's log line repeats about its answer, so a bad one can be looked into without its question.
RATED_FIELDS = ("rag.article_ids", "rag.cited_ids", "rag.top_score", "rag.opens_with_gap", "rag.follow_up",
                "gen_ai.response.model")
_providers = []


def default_exporter():
    return os.environ.get("DEMO_TELEMETRY") or ("otlp" if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") else "none")


def resource():
    """Who is sending. The environment's own OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES win over these defaults."""
    defaults = {
        "service.name": SERVICE,
        "service.version": os.environ.get("K_REVISION", "local"),  # Cloud Run names each revision
        "service.instance.id": str(uuid.uuid4()),
        "deployment.environment.name": "dev",
    }
    return Resource.create().merge(Resource(defaults)).merge(OTELResourceDetector().detect())


class JsonLines(logging.Formatter):
    """One JSON object per event, with the trace and span IDs, for Cloud Run's own log store."""

    STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime", "taskName"}

    def format(self, record):
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "severity": record.levelname,
            "message": record.getMessage(),
        }
        context = trace.get_current_span().get_span_context()
        if context.is_valid:
            entry["trace_id"] = format(context.trace_id, "032x")
            entry["span_id"] = format(context.span_id, "016x")
        entry |= {key: value for key, value in vars(record).items() if key not in self.STANDARD}
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup(exporter=None, *, span_exporter=None, metric_reader=None, log_exporter=None):
    """Install the SDK as OpenTelemetry's global providers, once per process; later calls do nothing.

    The keyword arguments add in-memory exporters for the tests.
    """
    if _providers:
        return
    exporter = exporter or default_exporter()
    if os.environ.get("OTEL_SDK_DISABLED", "").lower() == "true":
        exporter = "none"
    if exporter not in EXPORTERS:
        sys.exit(f"DEMO_TELEMETRY must be one of {', '.join(EXPORTERS)}, not {exporter!r}")
    who = resource()
    tracers = TracerProvider(resource=who)
    loggers = LoggerProvider(resource=who)
    readers = []
    if exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        tracers.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        readers.append(PeriodicExportingMetricReader(OTLPMetricExporter()))
        loggers.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter()))
    elif exporter == "console":
        tracers.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        readers.append(PeriodicExportingMetricReader(ConsoleMetricExporter()))
        loggers.add_log_record_processor(SimpleLogRecordProcessor(ConsoleLogRecordExporter()))
    if span_exporter:
        tracers.add_span_processor(SimpleSpanProcessor(span_exporter))
    if metric_reader:
        readers.append(metric_reader)
    if log_exporter:
        loggers.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
    meters = MeterProvider(resource=who, metric_readers=readers, views=VIEWS)
    trace.set_tracer_provider(tracers)
    metrics.set_meter_provider(meters)
    set_logger_provider(loggers)
    _providers.extend([tracers, meters, loggers])

    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(JsonLines())
    LOG.addHandler(stdout)
    LOG.addHandler(LoggingHandler(logger_provider=loggers))
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    # Server errors with their tracebacks go to Loki too.
    logging.getLogger("uvicorn.error").addHandler(LoggingHandler(logger_provider=loggers))
    LOG.info("telemetry on", extra={"otel.event.name": "rag.telemetry", "rag.exporter": exporter})


def flush():
    """Send what's waiting, before Cloud Run stops the instance."""
    for provider in _providers:
        provider.force_flush()


class NewTraces(TextMapPropagator):
    """Reads no trace headers and writes none, so every request is the root of its own trace."""

    def extract(self, carrier, context=None, getter=None):
        return context if context is not None else Context()

    def inject(self, carrier, context=None, setter=None):
        pass

    @property
    def fields(self):
        return set()


def instrument(app):
    """A server span and the HTTP metrics for every request but the static files.

    Every request starts its own trace, because the demo is where requests come in and the trace context they arrive
    with isn't ours. Cloud Run's front end adds a traceparent header to each request, with its own sampling decision:
    continuing it left most requests with no trace at all (Google marks most as not sampled) and the rest without a
    root span, since Google's span never reaches Grafana. A visitor could also send one. The demo calls no services
    that read trace headers, so nothing is lost by not passing them on.
    """
    propagate.set_global_textmap(NewTraces())
    FastAPIInstrumentor.instrument_app(app, excluded_urls="/static/", exclude_spans=["receive", "send"])


def trace_id():
    """The current trace's ID, which the page shows as the answer's reference."""
    context = trace.get_current_span().get_span_context()
    return format(context.trace_id, "032x") if context.is_valid else ""


def record_spend(day, total, daily_cap, total_cap):
    SPEND.set(day, {"rag.period": "today"})
    SPEND.set(total, {"rag.period": "total"})
    SPEND_CAP.set(daily_cap, {"rag.period": "today"})
    SPEND_CAP.set(total_cap, {"rag.period": "total"})


def record_request(fields, error=None):
    """The request's one summary log line (a "canonical log line"), its count, and the main facts on its span."""
    fields = {key: value for key, value in fields.items() if value is not None}
    fields.setdefault("rag.outcome", "error")
    outcome = fields["rag.outcome"]
    trace.get_current_span().set_attributes({key: fields[key] for key in SPAN_FIELDS if key in fields})
    REQUESTS.add(1, {"rag.outcome": outcome})
    if outcome == "live":
        ANSWERS.add(1, {"rag.opens_with_gap": fields["rag.opens_with_gap"], "rag.cites_articles": fields["rag.cited_count"] > 0})
    failed = outcome == "error"
    cause = error and (error.__cause__ or error)
    LOG.log(
        logging.ERROR if failed else logging.INFO,
        f"ask: {outcome}",
        extra=fields,
        exc_info=(type(cause), cause, cause.__traceback__) if failed and cause else None,
    )


def record_feedback(reference, helpful, facts):
    """A visitor's thumbs up or down. rag.reference is the trace ID of the answer, not of this request."""
    FEEDBACK.add(1, {"rag.helpful": helpful})
    LOG.info(
        "feedback: helpful" if helpful else "feedback: not helpful",
        extra={"otel.event.name": "rag.feedback", "rag.helpful": helpful, "rag.reference": reference} | facts,
    )
