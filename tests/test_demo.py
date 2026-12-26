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


class FakePipeline:
    max_usd = 0.03  # every answer costs the most it can, unless a test says otherwise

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


@contextmanager
def demo(tmp_path, pipeline=None, **settings):
    pipeline = pipeline or FakePipeline()
    loaded = []

    def make_pipeline():
        loaded.append(True)
        return pipeline

    app = create_app(Settings(spend_file=str(tmp_path / "spend.json"), **settings), ARTICLES, EXAMPLES, make_pipeline)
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
    app = create_app(Settings(spend_file=str(tmp_path / "file" / "spend.json")), ARTICLES, EXAMPLES, lambda: pipeline)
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
