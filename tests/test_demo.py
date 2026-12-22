from contextlib import contextmanager

from fastapi.testclient import TestClient

from app.server import Settings, create_app

ARTICLES = {
    "a1": {"title": "Editing Your Site", "url": "https://support.wix.com/en/article/a1"},
    "a2": {"title": "Connecting a Domain", "url": "https://support.wix.com/en/article/a2"},
}
EXAMPLE = {"question": "How do I edit my site?", "answer": "Click Edit Site [1].", "retrieved_ids": ["a1", "a2"],
           "cited_ids": ["a1"]}
EXAMPLES = {"how do i edit my site?": EXAMPLE}


class FakePipeline:
    def __init__(self, fail=False):
        self.asked = []
        self.fail = fail

    def ask(self, question):
        self.asked.append(question)
        if self.fail:
            raise RuntimeError("Vertex AI is down")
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
    with demo(tmp_path, daily_usd=0.05) as (client, pipeline, _):
        assert ask(client, "first question").json()["source"] == "live"
        assert ask(client, "second question").json()["source"] == "live"
        assert ask(client, "third question").json()["paused"] is True
        assert client.get("/api/status").json()["mode"] == "replay"
    assert len(pipeline.asked) == 2
    with demo(tmp_path, daily_usd=0.05) as (client, pipeline, _):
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


def test_a_failed_answer_costs_nothing(tmp_path):
    with demo(tmp_path, pipeline=FakePipeline(fail=True)) as (client, _, _):
        assert ask(client, "How do I connect my domain?").status_code == 502
    assert not (tmp_path / "spend.json").exists()


def test_the_page_and_its_files_are_served(tmp_path):
    with demo(tmp_path) as (client, _, _):
        assert "Ask the Wix help center" in client.get("/").text
        assert client.get("/static/app.js").status_code == 200
