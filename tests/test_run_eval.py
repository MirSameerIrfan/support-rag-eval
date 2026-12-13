import json

import pytest
import run_eval


def log(tmp_path, monkeypatch, *calls):
    monkeypatch.setattr(run_eval, "RUNS", tmp_path)
    (tmp_path / "run.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls), encoding="utf-8")


def test_answered_questions_are_found_in_the_log(tmp_path, monkeypatch):
    log(tmp_path, monkeypatch, {"question_id": "q1", "config": {"max_results": 10}})
    assert set(run_eval.logged_calls("run", {"max_results": 10})) == {"q1"}
    assert run_eval.logged_calls("new-run", {"max_results": 10}) == {}


def test_a_run_cannot_mix_settings(tmp_path, monkeypatch):
    log(tmp_path, monkeypatch, {"question_id": "q1", "config": {"max_results": 10}})
    with pytest.raises(SystemExit):
        run_eval.logged_calls("run", {"max_results": 25})
