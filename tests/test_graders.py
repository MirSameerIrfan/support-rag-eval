from compare_graders import chance_good_scores_higher, kappa
from graders import article_text, judge_prompt


def test_kappa_rewards_agreement_beyond_chance():
    assert kappa([(True, True), (False, False)]) == 1
    assert kappa([(True, True), (True, False), (False, True), (False, False)]) == 0
    # Always saying "good" agrees 3 times in 4 here, but has learned nothing.
    assert kappa([(True, True), (True, True), (True, True), (False, True)]) == 0


def test_chance_good_scores_higher():
    assert chance_good_scores_higher([0.8, 0.9], [0.1, 0.2]) == 1
    assert chance_good_scores_higher([0.5], [0.5]) == 0.5
    assert chance_good_scores_higher([0.1], [0.9, 0.05]) == 0.5


def test_judge_gets_only_the_verdicts_that_fit_the_question():
    answerable = judge_prompt({"question": "Q", "answer": "A", "answerable": True}, ["article"], "bot")
    unanswerable = judge_prompt({"question": "Q", "answer": None, "answerable": False}, ["article"], "bot")
    assert "- partial:" in answerable
    assert "failed abstention" not in answerable
    assert "- failed abstention:" in unanswerable
    assert "None. The articles are believed" in unanswerable


def test_article_text_drops_the_tags():
    assert article_text("<h1>Title</h1><p>Click <b>Save</b>.</p>").startswith("Title\nClick")
