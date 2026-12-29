"""OpenTelemetry instruments for the answer pipeline (own_answer.py), written against the OpenTelemetry API only.

Without the SDK they do nothing, so eval runs are unchanged. The demo installs the SDK (app/telemetry.py), and then each
answer becomes a trace with a span per stage: embed, search, context and write. The two Gemini calls follow
OpenTelemetry's GenAI conventions (the gen_ai.* names), which are still marked Development:
https://github.com/open-telemetry/semantic-conventions-genai

Our own names start with rag. Never record question, prompt or answer text: demo visitors may type personal details.
"""

import time
from contextlib import contextmanager

from opentelemetry import metrics, trace
from opentelemetry.trace import SpanKind

TRACER = trace.get_tracer("support_rag.pipeline")
METER = metrics.get_meter("support_rag.pipeline")
PROVIDER = "gcp.vertex_ai"  # Gemini through aiplatform.googleapis.com

# Bucket boundaries the GenAI conventions advise.
DURATION_BUCKETS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60]
TOKEN_BUCKETS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]
# Ours: answers take 8 to 14 seconds, so the buckets need detail there.
STAGE_BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 7.5, 10, 15, 20, 30, 60]
SCORE_BUCKETS = [0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]

INFERENCE_SECONDS = METER.create_histogram(
    "gen_ai.client.inference.duration", unit="s", description="Time a GenAI inference call took, retries included",
    explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
)
INPUT_TOKENS = METER.create_counter("gen_ai.client.inference.usage.input_tokens", unit="{token}")
OUTPUT_TOKENS = METER.create_counter(
    "gen_ai.client.inference.usage.output_tokens", unit="{token}", description="Output tokens, thinking included"
)
REASONING_TOKENS = METER.create_counter("gen_ai.client.inference.usage.reasoning.output_tokens", unit="{token}")
INPUT_PER_CALL = METER.create_histogram(
    "gen_ai.client.inference.operation.input_tokens", unit="{token}", explicit_bucket_boundaries_advisory=TOKEN_BUCKETS
)
OUTPUT_PER_CALL = METER.create_histogram(
    "gen_ai.client.inference.operation.output_tokens", unit="{token}", explicit_bucket_boundaries_advisory=TOKEN_BUCKETS
)
COST = METER.create_counter("rag.cost.usd", unit="{USD}", description="What the model calls cost, in US dollars")
STAGE_SECONDS = METER.create_histogram(
    "rag.stage.duration", unit="s", description="Time each stage of answering took",
    explicit_bucket_boundaries_advisory=STAGE_BUCKETS,
)
TOP_SCORE = METER.create_histogram(
    "rag.retrieval.top_score", unit="1", description="How well the best article piece matched the question (cosine)",
    explicit_bucket_boundaries_advisory=SCORE_BUCKETS,
)
RETRIES = METER.create_counter("rag.upstream.retries", unit="{retry}", description="Google API calls tried again")


def gen_ai_attributes(operation, model):
    return {"gen_ai.operation.name": operation, "gen_ai.provider.name": PROVIDER, "gen_ai.request.model": model}


def failure(exception):
    return {"error.type": type(exception).__qualname__}


@contextmanager
def stage(name, span_name=None, kind=SpanKind.INTERNAL, attributes=None):
    """One stage of answering: a span, and its time in rag.stage.duration."""
    started = time.perf_counter()
    error = {}
    with TRACER.start_as_current_span(span_name or name, kind=kind, attributes=attributes) as span:
        try:
            yield span
        except Exception as exception:
            error = failure(exception)
            span.set_attributes(error)
            raise
        finally:
            STAGE_SECONDS.record(time.perf_counter() - started, {"rag.stage": name} | error)


def embedding(model):
    """The Gemini call that embeds the question."""
    return stage("embed", f"embeddings {model}", SpanKind.CLIENT, gen_ai_attributes("embeddings", model))


@contextmanager
def generation(model, stage_name="write"):
    """A Gemini call that generates text, with its time in gen_ai.client.inference.duration.

    Writing the answer is stage "write". The demo's safety check and follow-up rewrite are "safety" and "rewrite".
    """
    attributes = gen_ai_attributes("generate_content", model)
    started = time.perf_counter()
    error = {}
    with stage(stage_name, f"generate_content {model}", SpanKind.CLIENT, attributes) as span:
        try:
            yield span
        except Exception as exception:
            error = failure(exception)
            raise
        finally:
            INFERENCE_SECONDS.record(time.perf_counter() - started, attributes | error)


def record_search(span, article_ids, top_score):
    span.set_attributes({"rag.article_ids": article_ids, "rag.top_score": top_score})
    TOP_SCORE.record(top_score)


def record_generation(span, response, model, tokens, usd):
    """Tokens and cost on the span and in the metrics. The conventions count thinking as output."""
    attributes = gen_ai_attributes("generate_content", model)
    output = tokens["output"] + tokens["thinking"]
    reasons = [getattr(c.finish_reason, "name", str(c.finish_reason)).lower() for c in response.candidates or []
               if c.finish_reason]
    span.set_attributes({
        "gen_ai.response.model": response.model_version or model,
        "gen_ai.usage.input_tokens": tokens["input"],
        "gen_ai.usage.output_tokens": output,
        "gen_ai.usage.reasoning.output_tokens": tokens["thinking"],
        "gen_ai.response.finish_reasons": reasons,
        "rag.cost_usd": usd,
    })
    if response.response_id:
        span.set_attribute("gen_ai.response.id", response.response_id)
    text = attributes | {"gen_ai.token.modality": "text"}
    INPUT_TOKENS.add(tokens["input"], text)
    OUTPUT_TOKENS.add(output, text)
    if tokens["thinking"]:
        REASONING_TOKENS.add(tokens["thinking"], attributes)
    INPUT_PER_CALL.record(tokens["input"], attributes)
    OUTPUT_PER_CALL.record(output, attributes)
    COST.add(usd, {"gen_ai.request.model": model})


def note_retry(error, code, attempt, wait):
    """A Google API call that failed and will be tried again: an event on the current span, and a count."""
    attributes = failure(error) | {"http.response.status_code": code}
    trace.get_current_span().add_event("retry", attributes | {"rag.attempt": attempt, "rag.wait_seconds": wait})
    RETRIES.add(1, attributes)
