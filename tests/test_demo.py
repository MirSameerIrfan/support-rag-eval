import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import embeddings
import own_answer
import pytest
from fastapi.testclient import TestClient
from google.api_core.exceptions import NotFound, PreconditionFailed
from google.cloud import storage
from google.genai.errors import APIError

from app import server
from app.server import Settings, Spend, create_app, today

ARTICLES = {
    "a1": {"title": "Editing Your Site", "url": "https://support.wix.com/en/article/a1"},
    "a2": {"title": "Connecting a Domain", "url": "https://support.wix.com/en/article/a2"},
}
EXAMPLE = {"question": "How do I edit my site?", "answer": "Click Edit Site [1].", "retrieved_ids": ["a1", "a2"],
           "cited_ids": ["a1"]}
EXAMPLES = {"how do i edit my site?": EXAMPLE}


class FakeSafety:
    """Lets everything through for free, unless a test says otherwise."""

    def __init__(self, verdict="allow", usd=0.0, max_usd=0.0, fail=None):
        self.verdict, self.usd, self.max_usd, self.fail = verdict, usd, max_usd, fail
        self.checked = []

    def check(self, question, history=()):
        self.checked.append((question, list(history)))
        if self.fail:
            raise self.fail
        by = None if self.verdict == "allow" else "policy"
        return {"verdict": self.verdict, "by": by, "usd": self.usd, "seconds": 0.5, "model_version": "m-001"}


class FakePipeline:
    max_usd = 0.03  # every answer costs the most it can, unless a test says otherwise
    max_rewrite_usd = 0.0

    def __init__(self, fail=False, during=None):
        self.asked = []
        self.fail = fail
        self.during = during  # called while the answer is being written

    def ask(self, question):
        self.asked.append(question)
        if self.during:
            self.during()
        if self.fail:
            raise self.fail if isinstance(self.fail, Exception) else RuntimeError("Vertex AI is down")
        record = {"answer": "Go to Domains [2].", "retrieved_ids": ["a1", "a2"], "cited_ids": ["a2"]}
        return {"usd": 0.03, "seconds": 7.5, "record": record}

    def stream(self, question, history=()):
        self.history = list(history)
        yield {"type": "found", "retrieved_ids": ["a1", "a2"], "usd": 0.0}
        result = self.ask(question)
        for word in result["record"]["answer"].split(" "):
            yield {"type": "text", "text": word + " "}
        yield {"type": "result", "seconds_first_text": 5.0} | result


@contextmanager
def demo(tmp_path, pipeline=None, safety=None, **settings):
    pipeline = pipeline or FakePipeline()
    safety = safety or FakeSafety()
    loaded = []

    def make_pipeline():
        loaded.append(True)
        return pipeline

    settings = Settings(spend_file=str(tmp_path / "spend.json"), **settings)
    app = create_app(settings, ARTICLES, EXAMPLES, make_pipeline, lambda template: safety)
    with TestClient(app) as client:
        yield client, pipeline, loaded


def saved(tmp_path):
    return json.loads((tmp_path / "spend.json").read_text())


def ask(client, question, address="1.2.3.4"):
    return client.post("/api/ask", json={"question": question}, headers={"x-forwarded-for": address})


def test_a_live_answer_numbers_its_articles_and_marks_the_cited_ones(tmp_path):
    with demo(tmp_path) as (client, pipeline, _):
        answer = ask(client, "How do I connect   my domain?").json()
    assert pipeline.asked == ["How do I connect my domain?"]
    assert answer["source"] == "live"
    assert answer["sources"] == [
        {"number": 1, "title": "Editing Your Site", "url": "https://support.wix.com/en/article/a1", "cited": False},
        {"number": 2, "title": "Connecting a Domain", "url": "https://support.wix.com/en/article/a2", "cited": True},
    ]
    assert '"usd": 0.03' in (tmp_path / "spend.json").read_text()


def test_examples_are_free_even_when_live_answers_are_paused(tmp_path):
    with demo(tmp_path, mode="replay") as (client, pipeline, loaded):
        answer = ask(client, "how do I edit my site?").json()
        paused = ask(client, "How do I connect my domain?").json()
    assert answer["source"] == "example"
    assert answer["sources"][0]["cited"] is True
    assert paused["paused"] is True
    assert pipeline.asked == [] and loaded == []


def test_live_switches_to_replay_once_the_daily_budget_is_spent_and_stays_there_after_a_restart(tmp_path):
    with demo(tmp_path, daily_usd=0.06) as (client, pipeline, _):
        assert ask(client, "first question").json()["source"] == "live"
        assert ask(client, "second question").json()["source"] == "live"
        assert ask(client, "third question").json()["paused"] is True
        assert client.get("/api/status").json()["mode"] == "replay"
    assert len(pipeline.asked) == 2
    with demo(tmp_path, daily_usd=0.06) as (client, pipeline, _):
        assert client.get("/api/status").json()["mode"] == "replay"


def test_live_stays_paused_once_the_total_budget_is_spent_even_on_a_new_day(tmp_path):
    (tmp_path / "spend.json").write_text('{"date": "2000-01-01", "usd": 0.04, "total": 0.05}')
    with demo(tmp_path, total_usd=0.05) as (client, pipeline, _):
        assert client.get("/api/status").json()["mode"] == "replay"
        assert ask(client, "How do I connect my domain?").json()["paused"] is True
    assert pipeline.asked == []


def test_each_visitor_gets_a_daily_number_of_new_questions(tmp_path):
    with demo(tmp_path, per_visitor=2) as (client, pipeline, _):
        assert ask(client, "one").status_code == 200
        assert ask(client, "two").status_code == 200
        assert ask(client, "three").status_code == 429
        assert ask(client, "how do I edit my site?").status_code == 200  # examples don't count
        assert ask(client, "three", address="5.6.7.8").status_code == 200
    assert pipeline.asked == ["one", "two", "three"]


def test_a_made_up_forwarded_address_does_not_reset_the_limit(tmp_path):
    with demo(tmp_path, per_visitor=1) as (client, pipeline, _):
        assert ask(client, "one").status_code == 200
        # Cloud Run appends the address it saw (1.2.3.4) after whatever the visitor sent
        assert ask(client, "two", address="9.9.9.9, 1.2.3.4").status_code == 429
    assert pipeline.asked == ["one"]


def test_off_turns_everyone_away_without_loading_the_pipeline(tmp_path):
    with demo(tmp_path, mode="off") as (client, _, loaded):
        assert client.get("/api/status").json()["mode"] == "off"
        assert ask(client, "how do I edit my site?").status_code == 503
    assert loaded == []


def test_empty_and_long_questions_are_turned_away(tmp_path):
    with demo(tmp_path) as (client, pipeline, _):
        assert ask(client, "   ").status_code == 400
        assert ask(client, "x" * 501).status_code == 400
    assert pipeline.asked == []


def test_an_answer_google_refuses_costs_nothing(tmp_path):
    busy = APIError(429, {"error": {"message": "Resource exhausted"}})
    with demo(tmp_path, pipeline=FakePipeline(fail=busy)) as (client, _, _):
        assert ask(client, "How do I connect my domain?").status_code == 502
    assert saved(tmp_path) == {"date": today(), "usd": 0.0, "total": 0.0, "held": {}}


def test_an_answer_that_fails_any_other_way_counts_as_the_most_it_could_cost(tmp_path):
    with demo(tmp_path, pipeline=FakePipeline(fail=TimeoutError())) as (client, _, _):
        assert ask(client, "How do I connect my domain?").status_code == 502
    assert saved(tmp_path) == {"date": today(), "usd": 0.03, "total": 0.03, "held": {}}


def test_questions_asked_at_the_same_time_cannot_pass_a_cap(tmp_path):
    pipeline = FakePipeline(during=lambda: time.sleep(0.05))
    with demo(tmp_path, pipeline, daily_usd=0.10, at_once=30) as (client, _, _), ThreadPoolExecutor(30) as pool:
        codes = list(pool.map(lambda n: ask(client, f"question {n}", address=f"10.0.0.{n}").status_code, range(60)))
    assert set(codes) <= {200, 503}
    assert len(pipeline.asked) == 3
    assert saved(tmp_path) == {"date": today(), "usd": 0.09, "total": 0.09, "held": {}}


def test_only_a_few_answers_are_written_at_once_and_being_turned_away_does_not_count(tmp_path):
    started, finish = threading.Semaphore(0), threading.Event()

    def wait():
        started.release()
        finish.wait(10)

    pipeline = FakePipeline(during=wait)
    with demo(tmp_path, pipeline, at_once=2, per_visitor=1) as (client, _, _), ThreadPoolExecutor(2) as pool:
        try:
            running = [pool.submit(ask, client, f"question {n}", f"10.0.0.{n}") for n in range(2)]
            assert all(started.acquire(timeout=10) for _ in running)
            turned_away = ask(client, "one more")
            example = ask(client, "how do I edit my site?")
        finally:
            finish.set()
        assert [answer.result().status_code for answer in running] == [200, 200]
        assert turned_away.status_code == 503
        assert turned_away.headers["retry-after"] == "10"
        assert example.status_code == 200
        assert ask(client, "one more").status_code == 200
    assert len(pipeline.asked) == 3


def test_no_answer_starts_when_the_spend_cannot_be_saved(tmp_path):
    (tmp_path / "file").write_text("")
    pipeline = FakePipeline()
    app = create_app(Settings(spend_file=str(tmp_path / "file" / "spend.json")), ARTICLES, EXAMPLES, lambda: pipeline,
                     lambda template: FakeSafety())
    with TestClient(app) as client:
        assert [ask(client, f"question {n}").status_code for n in range(3)] == [503, 503, 503]
        assert ask(client, "how do I edit my site?").status_code == 200
    assert pipeline.asked == []


def test_live_answers_pause_when_the_spend_cannot_be_read(tmp_path):
    (tmp_path / "spend.json").write_text('{"date": ')
    with demo(tmp_path) as (client, pipeline, _):
        assert client.get("/api/status").json()["mode"] == "replay"
        assert ask(client, "How do I connect my domain?").json()["paused"] is True
        assert ask(client, "how do I edit my site?").json()["source"] == "example"
    assert pipeline.asked == []


def test_a_paid_answer_is_still_given_when_its_cost_cannot_be_saved_and_the_hold_stays_counted(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("disk full")

    pipeline = FakePipeline(during=lambda: monkeypatch.setattr(Spend, "_save", fail))
    with demo(tmp_path, pipeline, daily_usd=0.03) as (client, _, _):
        assert ask(client, "first question").json()["source"] == "live"
        assert ask(client, "second question").status_code == 503
    assert len(pipeline.asked) == 1
    assert list(saved(tmp_path)["held"].values()) == [0.03]


def test_an_answer_that_uses_up_its_output_limit_on_thinking_is_an_error_and_is_charged(tmp_path):
    pipeline = FakePipeline()
    empty = {"answer": "", "retrieved_ids": ["a1"], "cited_ids": []}
    pipeline.ask = lambda question: {"usd": 0.03, "seconds": 7.5, "record": empty}
    with demo(tmp_path, pipeline) as (client, _, _):
        assert ask(client, "How do I connect my domain?").status_code == 502
    assert saved(tmp_path)["usd"] == 0.03


def test_the_real_pipeline_is_loaded_with_an_output_limit_and_a_timeout(monkeypatch):
    monkeypatch.setattr(own_answer, "Pipeline", lambda config, **limits: SimpleNamespace(config=config, **limits))
    pipeline = server.load_pipeline()
    assert (pipeline.max_output_tokens, pipeline.timeout_seconds) == (8192, 60)
    assert own_answer.most_usd(pipeline.config, pipeline.max_output_tokens) < 0.10
    assert pipeline.follow_ups["model"] == "gemini-3.5-flash"


def test_the_pipeline_gets_the_pieces_saved_in_the_image_when_there_are_some(monkeypatch, tmp_path):
    monkeypatch.setattr(own_answer, "Pipeline", lambda config, **options: SimpleNamespace(**options))
    monkeypatch.setattr(embeddings, "pieces_file", lambda words: tmp_path / f"pieces-{words}w.json")
    assert server.load_pipeline().pieces is None  # it splits the articles itself
    (tmp_path / "pieces-350w.json").write_text('{"a1:0": "Open Settings."}', encoding="utf-8")
    assert server.load_pipeline().pieces == {"a1:0": "Open Settings."}


def test_the_real_cost_replaces_the_hold(tmp_path):
    spend = Spend(str(tmp_path / "spend.json"), daily_usd=1.0, total_usd=10.0)
    first, second = spend.hold(0.10), spend.hold(0.10)
    assert spend.spent() == (0.0, 0.0)
    assert spend.settle(first, 0.03) == (0.03, 0.03)
    assert spend.settle(first, 0.03) == (0.03, 0.03)  # settling twice counts once
    assert saved(tmp_path)["held"] == {second: 0.10}


def test_a_hold_left_from_an_earlier_day_counts_towards_the_total(tmp_path):
    (tmp_path / "spend.json").write_text('{"date": "2000-01-01", "usd": 0.5, "total": 2.0, "held": {"x": 0.1}}')
    assert Spend(str(tmp_path / "spend.json"), daily_usd=1.0, total_usd=10.0).spent() == (0.0, 2.1)


class FakeStorage:
    """One Cloud Storage object that only accepts a save made from its latest version."""

    def __init__(self):
        self.text, self.generation, self.lock = None, 0, threading.Lock()

    def bucket(self, name):
        assert name == "bucket"
        return self

    def blob(self, name):
        assert name == "folder/spend.json"
        return FakeBlob(self)


class FakeBlob:
    def __init__(self, stored):
        self.stored, self.generation = stored, None

    def download_as_text(self, **_):
        with self.stored.lock:
            if self.stored.text is None:
                raise NotFound("no such object")
            text, self.generation = self.stored.text, self.stored.generation
        time.sleep(0.001)  # long enough for the other server to save in between
        return text

    def upload_from_string(self, text, content_type, if_generation_match, **_):
        with self.stored.lock:
            if if_generation_match != self.stored.generation:
                raise PreconditionFailed("somebody else saved first")
            self.stored.text, self.stored.generation = text, self.stored.generation + 1


@pytest.fixture
def cloud(monkeypatch):
    stored = FakeStorage()
    monkeypatch.setattr(storage, "Client", lambda: stored)
    return stored


def test_two_servers_sharing_a_cloud_storage_object_lose_no_spend(cloud):
    def until_saved(change, *args):
        while True:
            try:
                return change(*args)
            except RuntimeError:  # the other server saved first five times in a row, so nothing changed
                continue

    def serve():
        spend = Spend("gs://bucket/folder/spend.json", daily_usd=1.0, total_usd=10.0)
        for _ in range(10):
            until_saved(spend.settle, until_saved(spend.hold, 0.03), 0.02)

    servers = [threading.Thread(target=serve) for _ in range(2)]
    for thread in servers:
        thread.start()
    for thread in servers:
        thread.join(20)
    assert json.loads(cloud.text) == {"date": today(), "usd": 0.4, "total": 0.4, "held": {}}


def test_two_servers_cannot_pass_a_cap_together(cloud):
    one, two = (Spend("gs://bucket/folder/spend.json", daily_usd=0.05, total_usd=10.0) for _ in range(2))
    hold = one.hold(0.03)
    assert two.hold(0.03) is None
    one.settle(hold, 0.01)
    assert two.hold(0.03)


def test_the_page_and_its_files_are_served(tmp_path):
    with demo(tmp_path) as (client, _, _):
        assert "Ask the Wix help center" in client.get("/").text
        assert client.get("/static/app.js").status_code == 200


def stream(client, question, history=(), address="1.2.3.4"):
    """The streamed response, as a list of its parts."""
    body = {"question": question, "history": list(history), "stream": True}
    response = client.post("/api/ask", json=body, headers={"x-forwarded-for": address})
    assert response.headers["content-type"] == "application/x-ndjson"
    return [json.loads(line) for line in response.text.splitlines()]


def test_a_streamed_answer_sends_its_articles_then_its_text_then_everything(tmp_path):
    with demo(tmp_path) as (client, _, _):
        parts = stream(client, "How do I connect my domain?")
        whole = ask(client, "How do I connect my domain?").json()
    assert [part["type"] for part in parts] == ["sources", "text", "text", "text", "text", "done"]
    assert [source["title"] for source in parts[0]["sources"]] == ["Editing Your Site", "Connecting a Domain"]
    assert "".join(part["text"] for part in parts[1:-1]).strip() == parts[-1]["answer"]
    references = parts[-1].pop("reference"), whole.pop("reference")
    assert references[0] != references[1]
    assert parts[-1] == {"type": "done"} | whole
    assert saved(tmp_path)["usd"] == 0.06


def test_a_streamed_question_that_starts_no_answer_gets_an_ordinary_response(tmp_path):
    with demo(tmp_path, per_visitor=1) as (client, _, _):
        def send(question):
            return client.post("/api/ask", json={"question": question, "stream": True})

        assert send("how do I edit my site?").json()["source"] == "example"
        assert send("x" * 501).status_code == 400
        assert send("one").status_code == 200
        assert send("two").status_code == 429


def test_a_streamed_answer_that_fails_ends_with_an_error_and_gives_its_slot_back(tmp_path):
    with demo(tmp_path, pipeline=FakePipeline(fail=TimeoutError()), at_once=1) as (client, pipeline, _):
        assert [part["type"] for part in stream(client, "one")] == ["sources", "error"]
        pipeline.fail = None
        assert stream(client, "two")[-1]["type"] == "done"
    assert saved(tmp_path) == {"date": today(), "usd": 0.06, "total": 0.06, "held": {}}


def test_an_answer_finishes_and_is_charged_when_its_visitor_leaves_before_it_starts(tmp_path):
    """The generator that sends the lines is never read here, as when the page is closed straight away."""
    finish = threading.Event()
    pipeline = FakePipeline(during=lambda: finish.wait(10))
    app = create_app(Settings(spend_file=str(tmp_path / "spend.json"), at_once=1), ARTICLES, EXAMPLES,
                     lambda: pipeline, lambda template: FakeSafety())
    endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", "") == "/api/ask")
    request = SimpleNamespace(headers={}, client=None)
    with TestClient(app) as client:
        endpoint(server.Question(question="one", stream=True), request)
        assert ask(client, "two").status_code == 503  # the slot is taken while it's written
        finish.set()
    assert pipeline.asked == ["one"]
    assert saved(tmp_path) == {"date": today(), "usd": 0.03, "total": 0.03, "held": {}}


@pytest.mark.parametrize("verdict", ["harmful", "override"])
def test_a_question_the_safety_check_stops_is_never_answered_and_costs_only_the_check(tmp_path, verdict):
    safety = FakeSafety(verdict=verdict, usd=0.001, max_usd=0.01)
    with demo(tmp_path, safety=safety) as (client, pipeline, _):
        response = ask(client, "something it shouldn't help with").json()
        streamed = stream(client, "something it shouldn't help with")
    assert response == {"blocked": True, "message": server.BLOCKED[verdict]}
    assert streamed == [{"type": "done"} | response]  # not even the articles
    assert pipeline.asked == []
    assert saved(tmp_path) == {"date": today(), "usd": 0.002, "total": 0.002, "held": {}}


@pytest.mark.parametrize("error", [APIError(429, {"error": {"message": "Resource exhausted"}}), TimeoutError()])
def test_nothing_is_written_when_the_safety_check_cannot_run_and_the_most_it_could_cost_counts(tmp_path, error):
    with demo(tmp_path, safety=FakeSafety(fail=error, max_usd=0.01)) as (client, pipeline, _):
        assert ask(client, "How do I connect my domain?").status_code == 502
    assert pipeline.asked == []
    assert saved(tmp_path) == {"date": today(), "usd": 0.01, "total": 0.01, "held": {}}


def test_a_follow_up_that_times_out_before_its_articles_are_found_pays_for_the_check_and_the_rewrite(tmp_path):
    def stream(question, history):
        raise TimeoutError
        yield

    pipeline = FakePipeline()
    pipeline.max_rewrite_usd = 0.005
    pipeline.stream = stream
    with demo(tmp_path, pipeline, FakeSafety(usd=0.001, max_usd=0.01)) as (client, _, _):
        body = {"question": "and on mobile?", "history": [{"question": "one", "answer": "two"}]}
        assert client.post("/api/ask", json=body).status_code == 502
    assert saved(tmp_path) == {"date": today(), "usd": 0.006, "total": 0.006, "held": {}}


def test_the_hold_covers_the_safety_check_and_an_answer_google_refuses_still_pays_for_it(tmp_path):
    held = []
    busy = APIError(429, {"error": {"message": "Resource exhausted"}})
    pipeline = FakePipeline(fail=busy, during=lambda: held.extend(saved(tmp_path)["held"].values()))
    with demo(tmp_path, pipeline, FakeSafety(usd=0.001, max_usd=0.01)) as (client, _, _):
        assert ask(client, "How do I connect my domain?").status_code == 502
    assert held == [0.04]
    assert saved(tmp_path)["usd"] == 0.001


def test_a_follow_up_takes_the_last_turns_cut_to_size_to_the_pipeline_and_the_safety_check(tmp_path):
    turns = [{"question": f"question {n}", "answer": "x" * 5000} for n in range(4)]
    empty = {"question": " ", "answer": "made up"}
    safety = FakeSafety()
    with demo(tmp_path, safety=safety) as (client, pipeline, _):
        stream(client, "and on mobile?", turns)
        assert [turn["question"] for turn in pipeline.history] == ["question 2", "question 3"]
        assert {len(turn["answer"]) for turn in pipeline.history} == {server.MAX_ANSWER_BYTES}
        assert safety.checked == [("and on mobile?", pipeline.history)]
        stream(client, "a first question", [empty])
        assert pipeline.history == []


def test_earlier_turns_are_cut_by_bytes_so_the_hold_covers_any_language_and_lose_their_citation_markers(tmp_path):
    rare = "\U00020000"  # a rare CJK character: 4 bytes in UTF-8, and it can be as many tokens
    turns = [{"question": rare * 500, "answer": "Go to Domains [2] and click Connect [1, 3]. " + rare * 2000}]
    with demo(tmp_path) as (client, pipeline, _):
        stream(client, "and on mobile?", turns)
    [turn] = pipeline.history
    assert len(turn["question"].encode()) == server.MAX_CHARS
    assert len(turn["answer"].encode()) <= server.MAX_ANSWER_BYTES
    assert turn["answer"].startswith("Go to Domains and click Connect. ")


def test_the_hold_counts_the_longest_question_at_four_bytes_a_character():
    from prices import QUESTION_BYTES

    assert server.MAX_CHARS * 4 <= QUESTION_BYTES


@pytest.mark.parametrize("usd, counted", [(0.002, 0.002), (None, 0.01)])
def test_a_failed_safety_check_counts_its_real_cost_when_it_is_known(tmp_path, usd, counted):
    from safety import SafetyCheckFailed

    failure = SafetyCheckFailed("Model Armor gave no verdict", usd)
    with demo(tmp_path, safety=FakeSafety(fail=failure, max_usd=0.01)) as (client, pipeline, _):
        assert ask(client, "How do I connect my domain?").status_code == 502
    assert pipeline.asked == []
    assert saved(tmp_path)["usd"] == counted


def rate(client, reference, helpful=True):
    return client.post("/api/feedback", json={"reference": reference, "helpful": helpful}).status_code


def test_only_a_new_answer_can_be_rated_and_only_once(tmp_path):
    with demo(tmp_path) as (client, _, _):
        answer = ask(client, "How do I connect my domain?").json()
        example = ask(client, "how do I edit my site?")
        assert "reference" not in example.json()
        assert rate(client, example.headers["x-reference"]) == 404
        assert rate(client, "made up") == 404
        assert rate(client, answer["reference"]) == 204
        assert rate(client, answer["reference"], helpful=False) == 404


def test_the_server_remembers_only_the_latest_answers_for_rating(monkeypatch):
    monkeypatch.setattr(server, "RATEABLE", 2)
    ratings = server.Ratings()
    for n in range(3):
        ratings.add(f"r{n}", {"n": n})
    assert [ratings.take(f"r{n}") for n in range(3)] == [None, {"n": 1}, {"n": 2}]
