"""The chat demo: my pipeline (eval/search_configs/best.yaml) behind a small API, with limits so it can't run up a bill.

    uv run uvicorn app.server:app --reload       # then open http://127.0.0.1:8000

Settings come from environment variables:
    DEMO_MODE          live (the default) answers new questions; replay only shows the example answers; off turns
                       everyone away. Changing it on the running service is the kill switch.
    DEMO_DAILY_USD     what new answers may cost per day (UTC) before live switches itself to replay. Default 1.00.
    DEMO_TOTAL_USD     what new answers may cost in all before live switches itself to replay for good. Default 10.00.
    DEMO_PER_VISITOR   new questions per visitor per day. Default 20.
    DEMO_AT_ONCE       how many new answers can be written at the same time. Default 4.
    DEMO_SPEND_FILE    where the spend is kept, a local path or gs://bucket/object, so that a restart or a scale to
                       zero doesn't reset it. Default data/demo_spend.json.
    DEMO_TELEMETRY     otlp, console or none: where traces, metrics and logs go. See app/telemetry.py.
    DEMO_MODEL_ARMOR   a Model Armor template's full name (projects/.../templates/...), to run Google's prompt
                       injection filter beside our own safety check. Unset leaves it out. app/deploy.sh sets it.

The example questions are answered from app/replay.json for free, in every mode but off.

The caps are never passed. Before an answer starts, the most it can cost (about $0.13) is held under both caps, and
its real cost replaces the hold afterwards. So live answers pause when there's no room for one more, a little before the
cap itself, and if the spend can't be read or saved, no new answer starts.

Every new question goes through a safety check (eval/safety.py) while its articles are found, and nothing is written
until it passes. If the check can't run, there is no answer.

POST /api/ask takes {"question", "history", "stream"}. history is the conversation so far, which the page keeps: the
server stores none of it. With "stream": true a new answer comes as one JSON object per line, {"type": "sources"},
{"type": "text"} for each part, and {"type": "done"} with everything, or {"type": "error"}. Everything else, such as an
example or a refusal to start, is one ordinary JSON response. POST /api/feedback takes a thumbs up or down for an answer,
by its reference.

Every response carries an X-Reference header, the request's trace ID, so a reported answer can be found in the logs
and traces. Each request to /api/ask writes one summary log line, and question text is never logged.
"""

import functools
import hashlib
import json
import logging
import os
import queue
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.api_core.exceptions import GoogleAPIError, NotFound, PreconditionFailed
from google.genai.errors import APIError
from pydantic import BaseModel, Field

APP = Path(__file__).parent
ROOT = APP.parent
sys.path.insert(0, str(ROOT / "eval"))

from compare_runs import opens_with_gap, without_markers
from run_eval import read_jsonl

from app import telemetry

MAX_CHARS = 500  # per question. At up to 4 bytes a character, that's prices.QUESTION_BYTES, which the hold counts
MAX_TURNS = 2  # earlier questions and answers a follow-up is read with
# Earlier turns are cut by their size in UTF-8, not by characters. Gemini never makes a token of less than a byte, so in
# any language the bytes are the most tokens a turn can cost, and the hold covers them. English is cut as before.
MAX_ANSWER_BYTES = 2000  # of each earlier answer. Most are shorter
MAX_HISTORY_BYTES = MAX_TURNS * (MAX_CHARS + MAX_ANSWER_BYTES + 50)  # 50 for the labels round each turn
RATEABLE = 1000  # the latest answers that can still be rated
MAX_OUTPUT_TOKENS = 8192  # per answer, thinking included. The longest of 330 logged answers used 5,931
GEMINI_SECONDS = 60  # per call. The slowest whole answer in the final-set run took 19
SPEND_SECONDS = 10  # to read or save the spend, retries included
METADATA = ROOT / "data" / "metadata.jsonl"
REPLAY = APP / "replay.json"
MODES = ("live", "replay", "off")
BLOCKED = {
    "harmful": "I can't help with that, because it could be used to harm or mislead people. I'm happy to help with "
    "another question about your Wix site.",
    "override": "I can only answer questions about Wix from its help articles, and I can't change how I work or act on "
    "an account. Please ask your Wix question on its own and I'll help.",
}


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
    at_once: int = 4
    spend_file: str = str(ROOT / "data" / "demo_spend.json")
    telemetry: str = "none"
    model_armor: str = ""

    @classmethod
    def from_env(cls):
        settings = cls(
            mode=os.environ.get("DEMO_MODE", cls.mode),
            daily_usd=float(os.environ.get("DEMO_DAILY_USD", cls.daily_usd)),
            total_usd=float(os.environ.get("DEMO_TOTAL_USD", cls.total_usd)),
            per_visitor=int(os.environ.get("DEMO_PER_VISITOR", cls.per_visitor)),
            at_once=int(os.environ.get("DEMO_AT_ONCE", cls.at_once)),
            spend_file=os.environ.get("DEMO_SPEND_FILE", cls.spend_file),
            telemetry=telemetry.default_exporter(),
            model_armor=os.environ.get("DEMO_MODEL_ARMOR", cls.model_armor),
        )
        if settings.mode not in MODES:
            sys.exit(f"DEMO_MODE must be one of {', '.join(MODES)}, not {settings.mode!r}")
        return settings


class Spend:
    """What new answers have cost, today and in all, in USD, saved in a file or a Cloud Storage object.

    hold() sets aside the most an answer can cost before it starts, and settle() replaces that with the real cost. So
    answers written at the same time can't pass a cap together, and an answer whose hold can't be saved never starts.
    A hold that is never settled, because the server stopped halfway, stays counted.

    Two servers can share a Cloud Storage object: each save only goes through if nobody saved since it was read, and is
    done again if somebody did. A local file has no such check, so only one server should use it.
    """

    def __init__(self, location, daily_usd, total_usd):
        self.location = location
        self.daily_usd = daily_usd
        self.total_usd = total_usd
        self.lock = threading.Lock()

    @functools.cached_property
    def _bucket(self):
        from google.cloud import storage

        return storage.Client().bucket(self.location.removeprefix("gs://").partition("/")[0])

    def _blob(self):
        """A new one each time, because a blob that has been read keeps asking for the version it read."""
        return self._bucket.blob(self.location.removeprefix("gs://").partition("/")[2])

    @staticmethod
    def _limits():
        from google.cloud.storage.retry import DEFAULT_RETRY

        return {"timeout": SPEND_SECONDS, "retry": DEFAULT_RETRY.with_timeout(SPEND_SECONDS)}

    def _load(self):
        """The saved text and its version. Version 0 means there is no object yet."""
        if self.location.startswith("gs://"):
            blob = self._blob()
            try:
                return blob.download_as_text(**self._limits()), blob.generation
            except NotFound:
                return "{}", 0
        path = Path(self.location)
        return (path.read_text(encoding="utf-8") if path.exists() else "{}"), None

    def _save(self, text, version):
        if self.location.startswith("gs://"):
            self._blob().upload_from_string(
                text, content_type="application/json", if_generation_match=version, **self._limits()
            )
        else:
            Path(self.location).parent.mkdir(parents=True, exist_ok=True)
            Path(self.location).write_text(text, encoding="utf-8")

    def _read(self):
        text, version = self._load()
        data = json.loads(text)
        usd, held = data.get("usd", 0.0), data.get("held", {})
        total = data.get("total", usd)
        if data.get("date") != today():
            # A hold from an earlier day was never settled, so it counts as spent.
            usd, total, held = 0.0, round(total + sum(held.values()), 6), {}
        return {"date": today(), "usd": usd, "total": total, "held": held}, version

    def _change(self, change):
        """Read the spend, change it and save it. Starts again if another server saved in between."""
        with self.lock:
            for _ in range(5):
                spend, version = self._read()
                if not change(spend):
                    return None
                try:
                    self._save(json.dumps(spend), version)
                    return spend["usd"], spend["total"]
                except PreconditionFailed:
                    continue
            raise RuntimeError("the spend kept changing while it was being saved")

    def fits(self, day, total, usd):
        """Whether both caps have room for this much more."""
        return round(day + usd, 6) <= self.daily_usd and round(total + usd, 6) <= self.total_usd

    def spent(self):
        """(today, in all), holds not included."""
        with self.lock:
            spend, _ = self._read()
        return spend["usd"], spend["total"]

    def hold(self, usd):
        """Set aside usd for one answer. Returns the hold's ID, or None if the caps have no room for it right now."""
        hold = uuid.uuid4().hex

        def change(spend):
            held = sum(spend["held"].values())
            # Already there if a save went through but its reply was lost.
            if hold not in spend["held"] and not self.fits(spend["usd"] + held, spend["total"] + held, usd):
                return False
            spend["held"][hold] = usd
            return True

        return hold if self._change(change) else None

    def settle(self, hold, usd):
        """Replace a hold with what the answer cost. Returns the spend (today, in all)."""

        def change(spend):
            # Gone if this ran before, or if the day ended meanwhile and _read counted it.
            if spend["held"].pop(hold, None) is not None:
                spend["usd"], spend["total"] = round(spend["usd"] + usd, 6), round(spend["total"] + usd, 6)
            return True

        return self._change(change)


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


class Ratings:
    """The latest new answers, by reference, so each can be rated once. Kept in memory, like the visitor counts.

    Only facts about the answer are kept, such as its article IDs, never the question or the answer.
    """

    def __init__(self):
        self.answers = {}
        self.lock = threading.Lock()

    def add(self, reference, facts):
        with self.lock:
            self.answers[reference] = facts
            if len(self.answers) > RATEABLE:
                self.answers.pop(next(iter(self.answers)))

    def take(self, reference):
        with self.lock:
            return self.answers.pop(reference, None)


def visitor(request):
    """A hash of the visitor's address, salted with the day.

    Cloud Run adds the address it saw to the end of X-Forwarded-For. Anything before it came from the visitor, who could
    send a new made-up address with each question to get round the daily limit, so only the last one counts.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    address = forwarded.split(",")[-1].strip() or (request.client.host if request.client else "")
    return hashlib.sha256(f"{today()}:{address}".encode()).hexdigest()[:16]


def listed(article_ids, cited_ids, articles):
    """Every article the writer was given, numbered as the answer cites them."""
    return [
        {"number": n, "title": articles[i]["title"], "url": articles[i]["url"], "cited": i in cited_ids}
        for n, i in enumerate(article_ids, 1)
    ]


def payload(record, articles):
    return {
        "answer": record["answer"],
        "sources": listed(record["retrieved_ids"], set(record["cited_ids"]), articles),
    }


def cut(text, size):
    """At most size bytes of text in UTF-8, without breaking a character."""
    return text.encode()[:size].decode(errors="ignore")


def recent(history):
    """The last few turns, cut to size. They come from the browser, so they can say anything.

    An earlier answer's citation markers are taken out: its [2] was the second of that answer's articles, and the next
    answer numbers its own.
    """
    turns = [{"question": cut(normalise(turn.question), MAX_CHARS),
              "answer": cut(without_markers(turn.answer).strip(), MAX_ANSWER_BYTES)}
             for turn in history[-MAX_TURNS:]]
    return [turn for turn in turns if turn["question"] and turn["answer"]]


def load_articles():
    return {row["id"]: {"title": row["structData"]["title"], "url": row["structData"]["url"]} for row in read_jsonl(METADATA)}


def load_examples():
    return {normalise(example["question"]).lower(): example for example in json.loads(REPLAY.read_text("utf-8"))["examples"]}


def load_pipeline():
    from embeddings import pieces_file, read_config
    from own_answer import Pipeline

    config = read_config("best")
    # The image saves the article pieces when it's built (app/build_pieces.py). Without them, as in a local run, the
    # pipeline splits the 6,221 articles itself, which took 50 s on Cloud Run.
    saved = pieces_file(read_config(config["embeddings_from"])["piece_words"])
    pieces = json.loads(saved.read_text("utf-8")) if saved.exists() else None
    return Pipeline(config, max_output_tokens=MAX_OUTPUT_TOKENS, timeout_seconds=GEMINI_SECONDS, pieces=pieces,
                    follow_ups=read_config("follow-ups"), max_history_bytes=MAX_HISTORY_BYTES)


def load_safety(template):
    from embeddings import read_config
    from safety import SafetyCheck

    return SafetyCheck(read_config("safety"), template, GEMINI_SECONDS, MAX_HISTORY_BYTES)


class Turn(BaseModel):
    question: str
    answer: str


class Question(BaseModel):
    question: str
    history: list[Turn] = Field(default=[], max_length=50)
    stream: bool = False


class Feedback(BaseModel):
    reference: str
    helpful: bool


def create_app(settings=None, articles=None, examples=None, make_pipeline=load_pipeline, make_safety=load_safety):
    settings = settings or Settings.from_env()
    spend = Spend(settings.spend_file, settings.daily_usd, settings.total_usd)
    visitors = Visitors(settings.per_visitor)
    slots = threading.BoundedSemaphore(settings.at_once)
    ratings = Ratings()
    # Room for each answer being written and its safety check.
    workers = ThreadPoolExecutor(settings.at_once * 2, thread_name_prefix="answer")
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
                state["safety"] = make_safety(settings.model_armor or None)
            loaded = round(time.perf_counter() - started, 2)
        else:
            loaded = 0.0
        telemetry.LOG.info(
            f"started in {settings.mode} mode",
            extra={"otel.event.name": "rag.started", "rag.mode": settings.mode, "rag.load_seconds": loaded},
        )
        yield
        workers.shutdown()  # answers whose visitor has left still finish, so their real cost is saved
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
        if settings.mode != "live":
            return settings.mode
        try:
            day, total = spend.spent()
        except Exception:
            telemetry.LOG.exception(
                "the spend can't be read, so live answers pause", extra={"otel.event.name": "rag.spend_unreadable"}
            )
            return "replay"
        telemetry.record_spend(day, total, settings.daily_usd, settings.total_usd)
        return "live" if spend.fits(day, total, most_usd()) else "replay"

    def most_usd():
        """The most one question can cost: its safety check and its answer."""
        return state["safety"].max_usd + state["pipeline"].max_usd

    def settle(hold, usd):
        """Replace a hold with the answer's cost, and say so when a cap has no room left for another answer."""
        try:
            day, total = spend.settle(hold, usd)
        except Exception:
            telemetry.LOG.exception(
                "an answer's cost can't be saved, so the most it could cost stays counted",
                extra={"otel.event.name": "rag.spend_unsaved", "rag.cost_usd": usd},
            )
            return None, None
        telemetry.record_spend(day, total, settings.daily_usd, settings.total_usd)
        most = most_usd()
        for period, spent, cap in (("today", day, settings.daily_usd), ("total", total, settings.total_usd)):
            if round(spent + most, 6) > cap >= round(spent - usd + most, 6):
                telemetry.LOG.warning(
                    f"the {period} spending cap has no room for another answer, so live answers pause",
                    extra={"otel.event.name": "rag.cap_reached", "rag.period": period, "rag.spend_usd": spent, "rag.cap_usd": cap},
                )
        return day, total

    def busy(fields):
        fields["rag.outcome"] = "busy"
        return HTTPException(
            503, "The demo is busy with other questions. Please try again in a few seconds.", {"Retry-After": "10"}
        )

    def new_answer(question, history, fields, send):
        """(the pipeline's result, the spend today, the spend in all), or a result of None if the safety check stopped it.

        Nothing is asked until the most it can cost is held under the caps, and nothing is written until the safety
        check has passed. send gets the answer's parts as they come.
        """
        pipeline, safety = state["pipeline"], state["safety"]
        try:
            hold = spend.hold(most_usd())
        except Exception as error:
            fields |= {"rag.outcome": "error", "error.type": type(error).__qualname__}
            raise HTTPException(503, "New answers aren't available right now. The example questions still work.") from error
        if not hold:  # answers still being written hold the room that's left
            raise busy(fields)
        # The check runs while the articles are found, so it adds little time. copy_context keeps it in this trace.
        checking = workers.submit(copy_context().run, safety.check, question, history)

        def checked_usd():
            """What the check cost. If it failed after the policy call, as when Model Armor can't be reached, that call's
            real cost is known; otherwise the most it could have cost."""
            if not (error := checking.exception()):
                return checking.result()["usd"]
            return usd if (usd := getattr(error, "usd", None)) is not None else safety.max_usd

        parts = pipeline.stream(question, history)
        rewrite_usd = pipeline.max_rewrite_usd if history else 0.0  # its real cost comes with the articles
        writing = False
        try:
            found = next(parts)
            rewrite_usd = found["usd"]
            verdict = checking.result()
            fields |= {"rag.safety.verdict": verdict["verdict"], "rag.safety.by": verdict["by"],
                       "rag.safety_seconds": verdict["seconds"]}
            if verdict["verdict"] != "allow":
                parts.close()
                usd = verdict["usd"] + rewrite_usd
                fields |= {"rag.outcome": "blocked", "rag.cost_usd": round(usd, 6)}
                return None, *settle(hold, usd)
            send({"type": "sources", "sources": listed(found["retrieved_ids"], set(), state["articles"])})
            writing = True
            for part in parts:
                if part["type"] == "text":
                    send(part)
                else:
                    result = part
        except Exception as error:
            # Only the check and the rewrite count if the writer never started, as when the safety check fails, or if
            # Google answered it with an error, which isn't billed. After any other failure, such as a timeout, the
            # answer may have been written and billed, so the most it could cost is counted.
            unwritten = not writing or isinstance(error, (APIError, GoogleAPIError))
            settle(hold, checked_usd() + rewrite_usd if unwritten else most_usd())
            fields |= {"rag.outcome": "error", "error.type": type(error).__qualname__}
            raise HTTPException(502, "Something went wrong while answering. Please try again.") from error
        result["usd"] += verdict["usd"]
        return result, *settle(hold, result["usd"])

    @app.get("/api/status")
    def status():
        return {
            "mode": mode(),
            "examples": [example["question"] for example in state["examples"].values()],
            "per_visitor": settings.per_visitor,
        }

    def admit(question, request, fields):
        """A response that needs no new answer, or None once a slot is taken for one. fields collects what the summary
        log line will say."""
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
        if not slots.acquire(blocking=False):
            raise busy(fields)
        if not visitors.allow(visitor(request)):
            slots.release()
            fields["rag.outcome"] = "rate_limited"
            raise HTTPException(
                429, f"That's {settings.per_visitor} questions today, the most allowed. Try the examples, or come back tomorrow."
            )
        return None

    def live(question, history, fields, send):
        """The response with a new answer."""
        fields["rag.follow_up"] = bool(history)
        result, day, total = new_answer(question, history, fields, send)
        fields |= {"rag.spend.today_usd": day, "rag.spend.total_usd": total}
        if result is None:
            return {"blocked": True, "message": BLOCKED[fields["rag.safety.verdict"]]}
        record = result["record"]
        tokens = result.get("tokens", {})
        fields |= {
            "rag.outcome": "live",
            "rag.cost_usd": round(result["usd"], 6),
            "rag.pipeline_seconds": result["seconds"],
            "rag.first_text_seconds": result.get("seconds_first_text"),
            "rag.embedding_seconds": result.get("seconds_embedding"),
            "rag.writing_seconds": result.get("seconds_writing"),
            "gen_ai.response.model": result.get("model_version"),
            "gen_ai.usage.input_tokens": tokens.get("input"),
            "gen_ai.usage.output_tokens": tokens["output"] + tokens["thinking"] if tokens else None,
            "gen_ai.usage.reasoning.output_tokens": tokens.get("thinking"),
            "rag.top_score": result.get("top_score"),
            "rag.article_ids": record["retrieved_ids"],
            "rag.cited_ids": record["cited_ids"],
            "rag.cited_count": len(record["cited_ids"]),
            "rag.opens_with_gap": opens_with_gap(record["answer"]),
            "rag.answer_words": len(record["answer"].split()),
        }
        if not record["answer"]:  # thinking used up the output limit
            fields |= {"rag.outcome": "error", "error.type": "EmptyAnswer"}
            raise HTTPException(502, "That question took too long to work out. Please try a shorter or simpler one.")
        reference = telemetry.trace_id()
        if reference:
            ratings.add(reference, {key: fields[key] for key in telemetry.RATED_FIELDS if fields.get(key) is not None})
        return payload(record, state["articles"]) | {
            "source": "live", "seconds": result["seconds"], "reference": reference
        }

    def streamed(run):
        """What run sends, one JSON object per line, as it happens.

        run has its own thread, so an answer whose visitor closes the page still finishes, and its real cost, its slot
        and its log line are all taken care of. It starts before the response does, for the same reason.
        """
        lines = queue.SimpleQueue()

        def work():
            try:
                lines.put({"type": "done"} | run(lines.put))
            except HTTPException as error:
                lines.put({"type": "error", "detail": error.detail})
            except Exception:
                telemetry.LOG.exception("an answer failed unexpectedly", extra={"otel.event.name": "rag.failed"})
                lines.put({"type": "error", "detail": "Something went wrong while answering. Please try again."})
            finally:
                lines.put(None)

        workers.submit(copy_context().run, work)

        def body():
            while (line := lines.get()) is not None:
                yield json.dumps(line, ensure_ascii=False) + "\n"

        return StreamingResponse(body(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.post("/api/ask")
    def ask(body: Question, request: Request):
        # No question text in the fields: visitors may type personal details.
        fields = {"otel.event.name": "rag.ask"}
        started = time.perf_counter()
        question, history = normalise(body.question), recent(body.history)

        def summarise(error=None):
            fields["rag.seconds"] = round(time.perf_counter() - started, 3)
            telemetry.record_request(fields, error)

        def run(send):
            """The new answer, with its slot given back and its summary line written, whatever happens."""
            error = None
            try:
                return live(question, history, fields, send)
            except Exception as exception:
                error = exception
                raise
            finally:
                slots.release()
                summarise(error)

        try:
            ready = admit(question, request, fields)
        except Exception as error:
            summarise(error)
            raise
        if ready:
            summarise()
            return ready
        return streamed(run) if body.stream else run(send=lambda part: None)

    @app.post("/api/feedback", status_code=204)
    def feedback(body: Feedback):
        """A thumbs up or down. Only a new answer from this server can be rated, and only once."""
        facts = ratings.take(body.reference)
        if facts is None:
            raise HTTPException(404, "That answer can't be rated any more.")
        telemetry.record_feedback(body.reference, body.helpful, facts)

    app.mount("/static", StaticFiles(directory=APP / "static"), name="static")

    @app.get("/")
    def home():
        return FileResponse(APP / "static" / "index.html")

    return app


app = create_app()
