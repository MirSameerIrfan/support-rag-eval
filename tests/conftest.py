"""OpenTelemetry's global providers can be set once per process, so the tests set them first, to in-memory exporters."""

import re

import pytest
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app import telemetry

SPANS = InMemorySpanExporter()
LOGS = InMemoryLogRecordExporter()
GAUGES = re.compile(r"rag\.spend")
METRICS = InMemoryMetricReader()
telemetry.setup("none", span_exporter=SPANS, metric_reader=METRICS, log_exporter=LOGS)


def metric_points():
    """{(metric name, attributes): value}: the sum for counters, the count for histograms, the value for gauges."""
    points = {}
    data = METRICS.get_metrics_data()
    for resource in data.resource_metrics if data else []:
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                for point in metric.data.data_points:
                    key = (metric.name, frozenset(point.attributes.items()))
                    points[key] = point.count if hasattr(point, "bucket_counts") else point.value
    return points


class Captured:
    """What the code under test sent: spans, log records and the change in each metric since the test began."""

    def __init__(self):
        SPANS.clear()
        LOGS.clear()
        self.before = metric_points()

    def spans(self):
        return SPANS.get_finished_spans()

    def logs(self):
        return [record.log_record for record in LOGS.get_finished_logs()]

    def metric(self, name, attributes=None):
        """The change in one metric since the test began, over points that have these attributes.

        Gauges give their latest value.
        """
        wanted = (attributes or {}).items()
        total = 0
        for (metric, point), value in metric_points().items():
            if metric == name and wanted <= dict(point).items():
                total += value if GAUGES.match(name) else value - self.before.get((metric, point), 0)
        return total


@pytest.fixture
def captured():
    return Captured()
