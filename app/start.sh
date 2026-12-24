#!/bin/sh
# Starts the demo in its container. On Cloud Run the Grafana credential arrives from Secret Manager as
# GRAFANA_OTLP_AUTH; this turns it into the OTLP header without printing it.
set -e
if [ -n "${GRAFANA_OTLP_AUTH:-}" ]; then
  OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20${GRAFANA_OTLP_AUTH}"
  export OTEL_EXPORTER_OTLP_HEADERS
  unset GRAFANA_OTLP_AUTH
fi
# No --forwarded-allow-ips: it would put the visitor's address in the traces' client.address.
exec uvicorn app.server:app --host 0.0.0.0 --port "${PORT:-8080}"
