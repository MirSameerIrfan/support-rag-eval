import json

import compare_graders
import graders
from compare_graders import agreement, chance_good_scores_higher, kappa
from graders import article_text


def test_kappa_rewards_agreement_beyond_chance():
    assert kappa([(True, True), (False, False)]) == 1
    assert kappa([(True, True), (True, False), (False, True), (False, False)]) == 0
    # Always saying "good" agrees 3 times in 4 here, but has learned nothing.
    assert kappa([(True, True), (True, True), (True, True), (False, True)]) == 0


def test_chance_good_scores_higher():
    assert chance_good_scores_higher([0.8, 0.9], [0.1, 0.2]) == 1
    assert chance_good_scores_higher([0.5], [0.5]) == 0.5
    assert chance_good_scores_higher([0.1], [0.9, 0.05]) == 0.5


def test_agreement_counts_both_kinds_of_mistake():
    hand = {"a": "correct", "b": "correct", "c": "partial", "d": "incorrect"}
    judge = {"a": "correct", "b": "partial", "c": "correct", "d": "partial"}
    cases = [{"id": i, "grade": {"verdict": verdict}} for i, verdict in hand.items()]
    result = agreement(cases, {i: {"verdict": verdict} for i, verdict in judge.items()})
    assert result["flawed answers caught"] == "1 of 2"
    assert result["good answers wrongly failed"] == "1 of 2"


def test_checklist_is_written_without_seeing_the_bot_answer(monkeypatch):
    prompts = []

    def fake_gemini(model, prompt, schema):
        prompts.append(prompt)
        if len(prompts) == 1:
            return {"goal": "cancel", "checklist": ["Click Cancel Plan"]}, (10, 1)
        return {"checks": [], "misleading": [], "solves": "partly"}, (20, 2)

    monkeypatch.setattr(graders, "ask_gemini", fake_gemini)
    result = graders.judge_correctness({"question": "How do I cancel?"}, ["article"], "BOT ANSWER")
    assert "BOT ANSWER" not in prompts[0]
    assert "BOT ANSWER" in prompts[1]
    assert "1. Click Cancel Plan" in prompts[1]
    assert result["verdict"] == "partial"
    assert result["tokens"] == [30, 3]


def test_a_reused_checklist_is_not_written_again(monkeypatch):
    prompts = []

    def fake_gemini(model, prompt, schema):
        prompts.append(prompt)
        return {"checks": [], "misleading": [], "solves": "yes"}, (20, 2)

    monkeypatch.setattr(graders, "ask_gemini", fake_gemini)
    earlier = {"goal": "cancel", "checklist": ["Click Cancel Plan"], "verdict": "partial", "solves": "partly"}
    result = graders.judge_correctness({"question": "How do I cancel?"}, ["article"], "BOT ANSWER", plan=earlier)
    assert len(prompts) == 1
    assert "1. Click Cancel Plan" in prompts[0]
    assert result["verdict"] == "correct"
    assert result["solves"] == "yes"


def test_article_text_drops_the_tags():
    assert article_text("<h1>Title</h1><p>Click <b>Save</b>.</p>").startswith("Title\nClick")


def test_parallel_grading_logs_results_and_survives_a_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(compare_graders, "gemini", lambda: None)

    def fail():
        raise ValueError("busy")

    path = tmp_path / "log.jsonl"
    compare_graders.log_in_parallel({"a": lambda: {"verdict": "correct"}, "b": fail}, path)
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"question_id": "a", "verdict": "correct"}]
