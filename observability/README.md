# Observability

[`dashboards/support-rag-demo.json`](dashboards/support-rag-demo.json) is the Grafana dashboard for the chat demo, in Grafana's v2 dashboard format (Grafana 12 and later). To load it, go to **Dashboards → New → Import** and pick the file. It uses Grafana Cloud's built-in data sources: `grafanacloud-prom`, `grafanacloud-logs` and `grafanacloud-traces`.

| Row | Panels |
|---|---|
| Traffic and errors | Questions per minute by outcome, error rate, Vertex AI retries by status code |
| Latency | Live answer time (p50 and p95), mean time per stage |
| Cost | Spend against the daily and total caps, cost per answer, tokens per answer, thinking share |
| Quality | Answers that open with a gap, answers that cite nothing, retrieval match score |
| Logs and traces | Requests slower than 8 seconds, from Tempo, and one log line per question, each linking to its trace |

The Environment dropdown filters every panel by `deployment.environment.name`, and red markers show when a spending cap was reached. Every panel has a description that says what normal looks like.

## Ratings

A thumbs up or down writes one `rag.feedback` log line with the answer's trace ID (`rag_reference`), its article IDs, its search score and the model version, and adds one to the `rag_feedback_total` metric. The question isn't kept, so a bad rating shows which articles were used, not what was asked. To list the bad ones in Loki:

```
{service_name="support-rag-demo"} | event_name="rag.feedback" | rag_helpful="false"
```

There's no dashboard panel for it yet.

## Alerts

[`alerts/`](alerts/) holds the alert rules, exported from Grafana in its provisioning format. Each rule links to its runbook in [`docs/runbooks/`](../docs/runbooks/).

| Rule | Fires when | Runbook |
|---|---|---|
| [`spend.yaml`](alerts/spend.yaml) | Today's spend passes 80% of the daily cap for a minute | [spend-cap.md](../docs/runbooks/spend-cap.md) |

I test each one with a fire drill: I run the demo locally with values that should trigger the rule, and check that the email arrives.

## Why answer time comes from the logs

Answer time comes from the summary log lines, not from a metric. A metric series only exists after its first event, so `rate()` never counts that event, and every restart starts new series. When I compared the panels with the server's own log, the metric panels had missed the first answer after each restart. That answer is the cold start, and it includes the slowest answer of the run (11.4 seconds). The logs and traces had it.
