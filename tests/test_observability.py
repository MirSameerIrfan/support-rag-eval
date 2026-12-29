"""The pipeline's spans and metrics, with fake Gemini calls: these tests cost nothing."""

from types import SimpleNamespace

import embeddings
import follow_ups
import numpy as np
import own_answer
import pytest
from google.genai import errors, types
from observability import TRACER
from opentelemetry.trace import SpanKind, StatusCode
from own_answer import BrokenStream

WRITER = "gemini-3.5-flash"
QUESTION = "How do I connect my domain? My email is jane@example.com"
GEN_AI = {"gen_ai.operation.name": "generate_content", "gen_ai.provider.name": "gcp.vertex_ai",
          "gen_ai.request.model": WRITER}


def response():
    return SimpleNamespace(
        text="Go to Domains [2].",
        usage_metadata=SimpleNamespace(prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=500),
        candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        model_version="gemini-3.5-flash-001",
        response_id="r1",
    )


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """The real Pipeline.ask over two articles, with the embedding and Gemini calls faked."""
    for i, title in (("a1", "Editing Your Site"), ("a2", "Connecting a Domain")):
        (tmp_path / f"{i}.html").write_text(f"<h1>{title}</h1><p>Some steps.</p>", encoding="utf-8")
    monkeypatch.setattr(own_answer, "HTML", tmp_path)
    monkeypatch.setattr(own_answer, "embed", lambda texts, model, dimensions, timeout_seconds: [[1.0, 0.0]])
    calls = SimpleNamespace(generate_content=lambda **_: response())
    monkeypatch.setattr(own_answer, "client", lambda: SimpleNamespace(models=calls))
    p = object.__new__(own_answer.Pipeline)
    p.max_output_tokens = p.timeout_seconds = None
    p.config = {"writer": WRITER, "articles": 2, "instructions": "Answer from the articles.",
                "long_article_words": 1200, "long_article_pieces": 3}
    p.search_config = {"embedding_model": "gemini-embedding-2", "dimensions": 2}
    p.search = SimpleNamespace(matrix=np.array([[0.9, 0.1], [0.2, 0.8]]), piece_ids=["a1:0", "a2:0"],
                               rank=lambda scores, limit: ["a1", "a2"])
    p.pieces = {"a1:0": "Some steps.", "a2:0": "Some steps."}
    p.rows = {"a1": [0], "a2": [1]}
    p.calls = calls
    return p


def test_an_answer_is_a_span_per_stage_under_the_request(pipeline, captured):
    with TRACER.start_as_current_span("request") as request:
        result = pipeline.ask(QUESTION)
    assert result["usd"] == pytest.approx((1000 * 1.50 + 600 * 9.00) / 1e6)
    assert result["top_score"] == 0.9
    spans = {span.name: span for span in captured.spans()}
    assert list(spans) == ["embeddings gemini-embedding-2", "search", "context", f"generate_content {WRITER}", "request"]
    assert all(span.parent.span_id == request.get_span_context().span_id for span in list(spans.values())[:4])

    write = spans[f"generate_content {WRITER}"]
    assert write.kind == SpanKind.CLIENT
    assert dict(write.attributes) == GEN_AI | {
        "gen_ai.response.model": "gemini-3.5-flash-001",
        "gen_ai.response.id": "r1",
        "gen_ai.usage.input_tokens": 1000,
        "gen_ai.usage.output_tokens": 600,
        "gen_ai.usage.reasoning.output_tokens": 500,
        "gen_ai.response.finish_reasons": ("stop",),
        "rag.cost_usd": pytest.approx(0.0069),
    }
    assert spans["search"].attributes["rag.article_ids"] == ("a1", "a2")
    assert spans["embeddings gemini-embedding-2"].attributes["gen_ai.operation.name"] == "embeddings"
    assert not [v for span in spans.values() for v in span.attributes.values() if "jane@example.com" in str(v)]


def part(text, output=None, thinking=0):
    """One part of a streamed answer. Gemini's running token count comes with it."""
    whole = response()
    whole.text = text
    whole.usage_metadata = output and SimpleNamespace(
        prompt_token_count=1000, candidates_token_count=output, thoughts_token_count=thinking
    )
    return whole


def test_a_streamed_answer_is_the_same_answer_with_the_same_cost(pipeline, captured):
    parts = [part(None), part("Go to ", 40, 500), part("Domains [2].", 100, 500)]
    pipeline.calls.generate_content_stream = lambda **_: iter(parts)
    whole = pipeline.ask(QUESTION)
    found, *text, result = pipeline.stream(QUESTION)
    assert found == {"type": "found", "retrieved_ids": ["a1", "a2"], "usd": 0.0}
    assert [event["text"] for event in text] == ["Go to ", "Domains [2]."]
    timings = {"type", "seconds", "seconds_embedding", "seconds_writing", "seconds_first_text"}
    assert {k: v for k, v in result.items() if k not in timings} == {k: v for k, v in whole.items() if k not in timings}
    assert whole["model_version"] == "gemini-3.5-flash-001"
    assert captured.metric("rag.cost.usd", {"gen_ai.request.model": WRITER}) == pytest.approx(2 * 0.0069)


def test_the_writer_is_not_called_until_the_articles_have_been_taken(pipeline):
    pipeline.calls.generate_content_stream = lambda **_: pytest.fail("called the writer")
    events = pipeline.stream(QUESTION)
    assert next(events)["type"] == "found"
    events.close()


def test_a_stream_that_breaks_partway_is_not_mistaken_for_a_call_google_refused(pipeline):
    def breaks(**_):
        yield part("Go to ", 40)
        raise errors.APIError(503, {"error": {"message": "unavailable"}})

    pipeline.calls.generate_content_stream = breaks
    with pytest.raises(BrokenStream):
        list(pipeline.stream(QUESTION))
    pipeline.calls.generate_content_stream = lambda **_: iter([part("no token count")])
    with pytest.raises(BrokenStream, match="token counts"):
        list(pipeline.stream(QUESTION))


def test_a_follow_up_is_searched_as_rewritten_and_answered_with_the_conversation(pipeline, monkeypatch, captured):
    history = [{"question": "How do I add a domain?", "answer": "Go to Domains."}]
    searched, written = [], []
    monkeypatch.setattr(own_answer, "embed", lambda texts, *_: searched.extend(texts) or [[1.0, 0.0]])
    pipeline.follow_ups = embeddings.read_config("follow-ups")
    pipeline.timeout_seconds = 60

    def rewrite(**call):
        assert "How do I add a domain?" in call["contents"]
        return part("How do I remove a domain?", 10)

    monkeypatch.setattr(follow_ups, "client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=rewrite)))
    pipeline.calls.generate_content_stream = lambda **call: written.append(call["contents"]) or iter([part("Yes.", 100)])
    found, _, result = pipeline.stream("and remove it?", history)
    rewrite_usd = (1000 * 1.50 + 10 * 9.00) / 1e6
    assert found["usd"] == pytest.approx(rewrite_usd)
    assert result["usd"] == pytest.approx(rewrite_usd + (1000 * 1.50 + 100 * 9.00) / 1e6)
    assert searched == ["task: search result | query: How do I remove a domain?"]
    assert "Customer: How do I add a domain?\n\nAssistant: Go to Domains." in written[0]
    assert written[0].endswith("## Customer's question\n\nand remove it?")
    assert captured.metric("rag.stage.duration", {"rag.stage": "rewrite"}) == 1


def test_the_demos_limits_reach_gemini_and_an_eval_run_sends_none(pipeline):
    sent = []
    pipeline.calls.generate_content = lambda **call: sent.append(call["config"]) or response()
    pipeline.ask(QUESTION)
    pipeline.max_output_tokens, pipeline.timeout_seconds = 8192, 60
    pipeline.ask(QUESTION)
    assert (sent[0].max_output_tokens, sent[0].http_options) == (None, None)
    assert (sent[1].max_output_tokens, sent[1].http_options.timeout) == (8192, 60_000)


def test_tokens_cost_and_time_are_counted(pipeline, captured):
    pipeline.ask(QUESTION)
    text = GEN_AI | {"gen_ai.token.modality": "text"}
    assert captured.metric("gen_ai.client.inference.usage.input_tokens", text) == 1000
    assert captured.metric("gen_ai.client.inference.usage.output_tokens", text) == 600
    assert captured.metric("gen_ai.client.inference.usage.reasoning.output_tokens", GEN_AI) == 500
    assert captured.metric("rag.cost.usd", {"gen_ai.request.model": WRITER}) == pytest.approx(0.0069)
    assert captured.metric("gen_ai.client.inference.duration", GEN_AI) == 1
    for name in ("embed", "search", "context", "write"):
        assert captured.metric("rag.stage.duration", {"rag.stage": name}) == 1
    assert captured.metric("rag.retrieval.top_score") == 1


def test_a_failed_gemini_call_fails_its_span_and_is_timed_with_its_error(pipeline, captured):
    def fail(**_):
        raise RuntimeError("quota")

    pipeline.calls.generate_content = fail
    with pytest.raises(RuntimeError):
        pipeline.ask(QUESTION)
    [write] = [span for span in captured.spans() if span.name.startswith("generate_content")]
    assert write.status.status_code == StatusCode.ERROR
    assert write.attributes["error.type"] == "RuntimeError"
    assert [event.name for event in write.events] == ["exception"]
    assert captured.metric("gen_ai.client.inference.duration", GEN_AI | {"error.type": "RuntimeError"}) == 1
    assert captured.metric("rag.stage.duration", {"rag.stage": "write", "error.type": "RuntimeError"}) == 1


def test_a_retried_call_is_an_event_and_a_count(monkeypatch, captured):
    monkeypatch.setattr(embeddings.time, "sleep", lambda seconds: None)
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) == 1:
            raise errors.APIError(429, {"error": {"message": "Resource exhausted"}})
        return "done"

    with TRACER.start_as_current_span("call"):
        assert embeddings.with_retries(flaky) == "done"
    [span] = captured.spans()
    [event] = span.events
    assert event.name == "retry"
    assert event.attributes["http.response.status_code"] == 429
    assert captured.metric("rag.upstream.retries", {"http.response.status_code": 429}) == 1
