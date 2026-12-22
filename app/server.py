"""The chat demo: my pipeline (eval/search_configs/best.yaml) behind a small API, with limits so it can't run up a bill.

    uv run uvicorn app.server:app --reload       # then open http://127.0.0.1:8000

Settings come from environment variables:
    DEMO_MODE          live (the default) answers new questions; replay only shows the example answers; off turns
                       everyone away. Changing it on the running service is the kill switch.
    DEMO_DAILY_USD     what new answers may cost per day (UTC) before live switches itself to replay. Default 1.00.
    DEMO_TOTAL_USD     what new answers may cost in all before live switches itself to replay for good. Default 10.00.
    DEMO_PER_VISITOR   new questions per visitor per day. Default 20.
    DEMO_SPEND_FILE    where the spend is kept, a local path or gs://bucket/object, so that a restart or a scale to
                       zero doesn't reset it. Default data/demo_spend.json.
    DEMO_TELEMETRY     otlp, console or none: where traces, metrics and logs go. See app/telemetry.py.

The example questions are answered from app/replay.json for free, in every mode but off.

Every response carries an X-Reference header, the request's trace ID, so a reported answer can be found in the logs
and traces. Each request to /api/ask writes one summary log line, and question text is never logged.
"""

import hashlib
import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

APP = Path(__file__).parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "eval"))

from compare_runs import opens_with_gap
from run_eval import read_jsonl

from app import telemetry

MAX_CHARS = 500
METADATA = ROOT / "data" / "metadata.jsonl"
REPLAY = APP / "replay.json"
MODES = ("live", "replay", "off")


def today():
    return datetime.now(UTC).date().isoformat()


def normalise(question):
    return " ".join(question.split())


@dataclass
class Settings:
    mode: str = "live"
    daily_usd: float = 1.0
    total_usd: float = 10.0
    per_visitor: int = 20
    spend_file: str = str(ROOT / "data" / "demo_spend.json")
    telemetry: str = "none"

    @classmethod
    def from_env(cls):
        settings = cls(
            mode=os.environ.get("DEMO_MODE", cls.mode),
            daily_usd=float(os.environ.get("DEMO_DAILY_USD", cls.daily_usd)),
            total_usd=float(os.environ.get("DEMO_TOTAL_USD", cls.total_usd)),
            per_visitor=int(os.environ.get("DEMO_PER_VISITOR", cls.per_visitor)),
            spend_file=os.environ.get("DEMO_SPEND_FILE", cls.spend_file),
            telemetry=telemetry.default_exporter(),
        )
        if settings.mode not in MODES:
            sys.exit(f"DEMO_MODE must be one of {', '.join(MODES)}, not {settings.mode!r}")
        return settings


class Spend:
    """The spend on new answers, today and in all, in USD, saved after each one in a file or a Cloud Storage object."""

    def __init__(self, location):
        self.location = location
        self.lock = threading.Lock()

    def _blob(self):
        from google.cloud import storage

        bucket, _, name = self.location.removeprefix("gs://").partition("/")
        return storage.Client().bucket(bucket).blob(name)

    def _load(self):
        if self.location.startswith("gs://"):
            from google.api_core.exceptions import NotFound

            try:
                return json.loads(self._blob().download_as_text())
            except NotFound:
                return {}
        path = Path(self.location)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save(self, data):
        text = json.dumps(data)
        if self.location.startswith("gs://"):
            self._blob().upload_from_string(text, content_type="application/json")
        else:
            Path(self.location).parent.mkdir(parents=True, exist_ok=True)
            Path(self.location).write_text(text, encoding="utf-8")

    @staticmethod
    def _split(data):
        day = data.get("usd", 0.0) if data.get("date") == today() else 0.0
        return day, data.get("total", data.get("usd", 0.0))

    def spent(self):
        """(today, in all)."""
        with self.lock:
            return self._split(self._load())

    def add(self, usd):
        with self.lock:
            day, total = self._split(self._load())
            day, total = round(day + usd, 6), round(total + usd, 6)
            self._save({"date": today(), "usd": day, "total": total})
            return day, total


class Visitors:
    """New questions per visitor per day, kept in memory. Only a hash of each address is kept."""

    def __init__(self, limit):
        self.limit = limit
        self.day = today()
        self.counts = {}
        self.lock = threading.Lock()

    def allow(self, visitor):
        with self.lock:
            if self.day != today():
                self.day, self.counts = today(), {}
            if self.counts.get(visitor, 0) >= self.limit:
                return False
            self.counts[visitor] = self.counts.get(visitor, 0) + 1
            return True


def visitor(request):
    """A hash of the visitor's address, salted with the day. Cloud Run puts the address in X-Forwarded-For."""
    forwarded = request.headers.get("x-forwarded-for", "")
    address = forwarded.split(",")[0].strip() or (request.client.host if request.client else "")
    return hashlib.sha256(f"{today()}:{address}".encode()).hexdigest()[:16]


def payload(record, articles):
    """The answer, with every article the writer was given, numbered as the answer cites them."""
    cited = set(record["cited_ids"])
    return {
        "answer": record["answer"],
        "sources": [
            {"number": n, "title": articles[i]["title"], "url": articles[i]["url"], "cited": i in cited}
            for n, i in enumerate(record["retrieved_ids"], 1)
        ],
    }


def load_articles():
    return {row["id"]: {"title": row["structData"]["title"], "url": row["structData"]["url"]} for row in read_jsonl(METADATA)}


def load_examples():
    return {normalise(example["question"]).lower(): example for example in json.loads(REPLAY.read_text("utf-8"))["examples"]}


def load_pipeline():
    from embeddings import read_config
    from own_answer import Pipeline

    return Pipeline(read_config("best"))


class Question(BaseModel):
    question: str


def create_app(settings=None, articles=None, examples=None, make_pipeline=load_pipeline):
    settings = settings or Settings.from_env()
    spend = Spend(settings.spend_file)
    visitors = Visitors(settings.per_visitor)
    state = {}

    @asynccontextmanager
    async def lifespan(_):
        telemetry.setup(settings.telemetry)
        # Request spans and the HTTP metrics replace uvicorn's access log, which also records visitors' addresses.
        logging.getLogger("uvicorn.access").disabled = True
        state["articles"] = articles if articles is not None else load_articles()
        state["examples"] = examples if examples is not None else load_examples()
        if settings.mode == "live":
            started = time.perf_counter()
            with telemetry.TRACER.start_as_current_span("load pipeline"):
                state["pipeline"] = make_pipeline()
            loaded = round(time.perf_counter() - started, 2)
        else:
            loaded = 0.0
        telemetry.LOG.info(
            f"started in {settings.mode} mode",
            extra={"otel.event.name": "rag.started", "rag.mode": settings.mode, "rag.load_seconds": loaded},
        )
        yield
        telemetry.flush()

    app = FastAPI(title="Wix help center demo", lifespan=lifespan, docs_url=None, redoc_url=None)
    telemetry.instrument(app)

    @app.middleware("http")
    async def reference(request, call_next):
        response = await call_next(request)
        if trace_id := telemetry.trace_id():
            response.headers["X-Reference"] = trace_id
        return response

    def mode():
        if settings.mode == "live":
            day, total = spend.spent()
            telemetry.record_spend(day, total, settings.daily_usd, settings.total_usd)
            if day >= settings.daily_usd or total >= settings.total_usd:
                return "replay"
        return settings.mode

    def charge(usd):
        """Add an answer's cost to the spend, and say so when it reaches a cap."""
        day, total = spend.add(usd)
        telemetry.record_spend(day, total, settings.daily_usd, settings.total_usd)
        for period, spent, cap in (("today", day, settings.daily_usd), ("total", total, settings.total_usd)):
            if spent >= cap > spent - usd:
                telemetry.LOG.warning(
                    f"the {period} spending cap is reached, so live answers pause",
                    extra={"otel.event.name": "rag.cap_reached", "rag.period": period, "rag.spend_usd": spent, "rag.cap_usd": cap},
                )
        return day, total

    @app.get("/api/status")
    def status():
        return {
            "mode": mode(),
            "examples": [example["question"] for example in state["examples"].values()],
            "per_visitor": settings.per_visitor,
        }

    def answer(question, request, fields):
        """The response to one question. fields collects what the summary log line will say."""
        if not question:
            fields["rag.outcome"] = "rejected"
            raise HTTPException(400, "Type a question first.")
        if len(question) > MAX_CHARS:
            fields["rag.outcome"] = "rejected"
            raise HTTPException(400, f"Please keep questions under {MAX_CHARS} characters.")
        current = mode()
        if current == "off":
            fields["rag.outcome"] = "off"
            raise HTTPException(503, "The demo is switched off for now.")
        if example := state["examples"].get(question.lower()):
            fields["rag.outcome"] = "example"
            return payload(example, state["articles"]) | {"source": "example"}
        if current == "replay":
            fields["rag.outcome"] = "paused"
            return {"paused": True, "message": "Live answers are paused, so only the example questions work for now."}
        if not visitors.allow(visitor(request)):
            fields["rag.outcome"] = "rate_limited"
            raise HTTPException(
                429, f"That's {settings.per_visitor} questions today, the most allowed. Try the examples, or come back tomorrow."
            )
        try:
            result = state["pipeline"].ask(question)
        except Exception as error:
            fields |= {"rag.outcome": "error", "error.type": type(error).__qualname__}
            raise HTTPException(502, "Something went wrong while answering. Please try again.") from error
        day, total = charge(result["usd"])
        record = result["record"]
        tokens = result.get("tokens", {})
        fields |= {
            "rag.outcome": "live",
            "rag.cost_usd": round(result["usd"], 6),
            "rag.spend.today_usd": day,
            "rag.spend.total_usd": total,
            "rag.pipeline_seconds": result["seconds"],
            "rag.embedding_seconds": result.get("seconds_embedding"),
            "rag.writing_seconds": result.get("seconds_writing"),
            "gen_ai.usage.input_tokens": tokens.get("input"),
            "gen_ai.usage.output_tokens": tokens.get("output", 0) + tokens.get("thinking", 0) if tokens else None,
            "gen_ai.usage.reasoning.output_tokens": tokens.get("thinking"),
            "rag.top_score": result.get("top_score"),
            "rag.article_ids": record["retrieved_ids"],
            "rag.cited_ids": record["cited_ids"],
            "rag.cited_count": len(record["cited_ids"]),
            "rag.opens_with_gap": opens_with_gap(record["answer"]),
            "rag.answer_words": len(record["answer"].split()),
        }
        return payload(record, state["articles"]) | {"source": "live", "seconds": result["seconds"]}

    @app.post("/api/ask")
    def ask(body: Question, request: Request):
        # No question text in the fields: visitors may type personal details.
        fields = {"otel.event.name": "rag.ask"}
        started = time.perf_counter()
        error = None
        try:
            return answer(normalise(body.question), request, fields)
        except Exception as exception:
            error = exception
            raise
        finally:
            fields["rag.seconds"] = round(time.perf_counter() - started, 3)
            telemetry.record_request(fields, error)

    app.mount("/static", StaticFiles(directory=APP / "static"), name="static")

    @app.get("/")
    def home():
        return FileResponse(APP / "static" / "index.html")

    return app


app = create_app()
