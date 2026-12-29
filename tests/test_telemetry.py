import io
import json
import logging
from contextlib import contextmanager

from opentelemetry.trace import StatusCode
from test_demo import FakePipeline, FakeSafety, ask, demo, rate, stream

from app import telemetry


class TokenPipeline(FakePipeline):
    """Answers like the real pipeline, with tokens, timings and a top score."""

    def ask(self, question):
        result = super().ask(question)
        return result | {"seconds_embedding": 0.4, "seconds_writing": 6.8, "top_score": 0.71,
                         "tokens": {"input": 9000, "output": 400, "thinking": 1600},
                         "model_version": "gemini-3.5-flash-001"}


@contextmanager
def json_lines():
    """What the server prints to stdout while the block runs, one JSON object per line."""
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(telemetry.JsonLines())
    telemetry.LOG.addHandler(handler)
    lines = []
    try:
        yield lines
    finally:
        telemetry.LOG.removeHandler(handler)
        lines.extend(json.loads(line) for line in buffer.getvalue().splitlines())


def server_span(captured):
    return next(span for span in captured.spans() if span.name == "POST /api/ask")


def asked(captured):
    return [log for log in captured.logs() if log.event_name == "rag.ask"]


def test_a_live_answer_is_one_trace_with_one_summary_log_line_found_by_its_reference(tmp_path, captured):
    with json_lines() as printed, demo(tmp_path, pipeline=TokenPipeline()) as (client, _, _):
        response = ask(client, "How do I connect my domain?")
    reference = response.headers["x-reference"]
    span = server_span(captured)
    assert format(span.context.trace_id, "032x") == reference
    assert span.attributes["rag.outcome"] == "live"
    assert span.attributes["http.route"] == "/api/ask"

    [log] = asked(captured)
    assert format(log.trace_id, "032x") == reference
    assert log.severity_text == "INFO"
    assert log.attributes["rag.article_ids"] == ("a1", "a2")
    assert log.attributes["rag.cited_ids"] == ("a2",)
    assert log.attributes["rag.cost_usd"] == 0.03
    assert log.attributes["gen_ai.usage.output_tokens"] == 2000  # thinking counts as output
    assert log.attributes["rag.opens_with_gap"] is False
    assert log.attributes["gen_ai.response.model"] == "gemini-3.5-flash-001"
    assert log.attributes["rag.safety.verdict"] == "allow"
    [line] = [line for line in printed if line.get("otel.event.name") == "rag.ask"]
    assert line["trace_id"] == reference
    assert line["rag.outcome"] == "live"

    assert captured.metric("rag.requests", {"rag.outcome": "live"}) == 1
    assert captured.metric("rag.answers", {"rag.opens_with_gap": False, "rag.cites_articles": True}) == 1
    assert captured.metric("rag.spend.usd", {"rag.period": "today"}) == 0.03
    assert captured.metric("http.server.request.duration", {"http.route": "/api/ask"}) == 1


def test_each_request_starts_its_own_trace_whatever_trace_header_it_arrives_with(tmp_path, captured):
    # What Cloud Run's front end adds to most requests: its own trace, marked not sampled (flags 00).
    incoming = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00"
    with demo(tmp_path, pipeline=TokenPipeline()) as (client, _, _):
        response = client.post("/api/ask", json={"question": "How do I connect my domain?"},
                               headers={"traceparent": incoming})
    span = server_span(captured)
    assert span.parent is None  # the root, so Grafana gets the whole trace
    assert format(span.context.trace_id, "032x") == response.headers["x-reference"] != incoming.split("-")[1]
    assert span.context.trace_flags.sampled


def test_every_outcome_is_counted(tmp_path, captured):
    with demo(tmp_path, per_visitor=1) as (client, _, _):
        ask(client, "   ")
        ask(client, "how do I edit my site?")
        ask(client, "first question")
        ask(client, "second question")
    with demo(tmp_path, mode="replay") as (client, _, _):
        ask(client, "a question while paused")
    with demo(tmp_path, mode="off") as (client, _, _):
        ask(client, "a question while off")
    with demo(tmp_path, pipeline=FakePipeline(fail=True)) as (client, _, _):
        ask(client, "a question that fails")
    with demo(tmp_path, safety=FakeSafety(verdict="harmful")) as (client, _, _):
        ask(client, "a question it shouldn't help with")
    outcomes = ("rejected", "example", "live", "rate_limited", "paused", "off", "error", "blocked")
    assert {o: captured.metric("rag.requests", {"rag.outcome": o}) for o in outcomes} == dict.fromkeys(outcomes, 1)
    assert [log.attributes["rag.outcome"] for log in asked(captured)] == [
        "rejected", "example", "live", "rate_limited", "paused", "off", "error", "blocked"
    ]


def test_a_streamed_answer_is_one_trace_with_one_summary_log_line_too(tmp_path, captured):
    with demo(tmp_path, pipeline=TokenPipeline()) as (client, _, _):
        done = stream(client, "How do I connect my domain?")[-1]
    [log] = asked(captured)
    assert format(log.trace_id, "032x") == done["reference"]
    assert log.attributes["rag.outcome"] == "live"
    assert log.attributes["rag.first_text_seconds"] == 5.0
    assert server_span(captured).attributes["rag.outcome"] == "live"


def test_a_rating_is_logged_with_the_facts_of_the_answer_it_is_about(tmp_path, captured):
    with demo(tmp_path, pipeline=TokenPipeline()) as (client, _, _):
        reference = ask(client, "How do I connect my domain?").json()["reference"]
        assert rate(client, reference, helpful=False) == 204
    [log] = [log for log in captured.logs() if log.event_name == "rag.feedback"]
    assert log.attributes["rag.reference"] == reference
    assert log.attributes["rag.helpful"] is False
    assert log.attributes["rag.article_ids"] == ("a1", "a2")
    assert captured.metric("rag.feedback", {"rag.helpful": False}) == 1


def test_a_failed_answer_is_logged_as_an_error_with_its_traceback_on_a_failed_span(tmp_path, captured):
    with demo(tmp_path, pipeline=FakePipeline(fail=True)) as (client, _, _):
        response = ask(client, "How do I connect my domain?")
    assert response.status_code == 502
    [log] = asked(captured)
    assert log.severity_text == "ERROR"
    assert log.attributes["error.type"] == "RuntimeError"
    assert "Vertex AI is down" in log.attributes["exception.stacktrace"]
    assert format(log.trace_id, "032x") == response.headers["x-reference"]
    assert server_span(captured).status.status_code == StatusCode.ERROR


def test_reaching_a_cap_is_a_warning_and_the_spend_gauges_show_it(tmp_path, captured):
    with demo(tmp_path, daily_usd=0.06) as (client, _, _):
        ask(client, "first question")
        ask(client, "second question")
        ask(client, "third question")
    [warning] = [log for log in captured.logs() if log.event_name == "rag.cap_reached"]
    assert warning.severity_text == "WARN"
    assert warning.attributes["rag.period"] == "today"
    assert captured.metric("rag.spend.usd", {"rag.period": "today"}) == 0.06
    assert captured.metric("rag.spend_cap.usd", {"rag.period": "today"}) == 0.06


def test_no_question_text_or_visitor_address_leaves_the_server(tmp_path, captured):
    private = "my email is jane@example.com, card 4111 1111"
    address = "203.0.113.7"
    with json_lines() as printed, demo(tmp_path, per_visitor=1) as (client, _, _):
        for question in (private, private, private + " " * 2 + "x" * 500):  # live, rate limited, too long
            ask(client, question, address=address)
    with demo(tmp_path, pipeline=FakePipeline(fail=True)) as (client, _, _):
        ask(client, private, address=address)
    with json_lines() as more, demo(tmp_path, safety=FakeSafety(verdict="harmful")) as (client, _, _):
        stream(client, private, [{"question": private, "answer": private}], address=address)
    with demo(tmp_path) as (client, _, _):
        done = stream(client, private, [{"question": private, "answer": private}], address=address)[-1]
        rate(client, done["reference"])
    printed += more

    sent = [span.name for span in captured.spans()]
    for span in captured.spans():
        sent += [str(value) for value in span.attributes.values()]
        sent += [str(value) for event in span.events for value in event.attributes.values()]
    for log in captured.logs():
        sent += [str(log.body), *(str(value) for value in log.attributes.values())]
    sent += [json.dumps(line) for line in printed]
    assert len(sent) > 50
    assert not [text for text in sent if "jane@example.com" in text or address in text]


def test_static_files_are_not_traced(tmp_path, captured):
    with demo(tmp_path) as (client, _, _):
        client.get("/static/app.js")
        client.get("/api/status")
    assert [span.name for span in captured.spans() if span.kind.name == "SERVER"] == ["GET /api/status"]
