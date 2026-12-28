import pytest
from rerank import queries_billed, reranked, score, within

CONFIG = {"depths": [1, 2], "usd_per_query": 0.001}


def test_an_article_ranks_by_its_best_piece_and_ties_keep_the_search_order():
    scores = {"a:0": 0.2, "a:1": 0.9, "b:0": 0.5, "c:0": 0.5}
    assert reranked(scores, ["c", "b", "a"]) == ["a", "c", "b"]


def test_negative_scores_rank_correctly():
    assert reranked({"a:0": -3.0, "b:0": -1.5, "b:1": -4.0}, ["a", "b"]) == ["b", "a"]


def test_a_candidate_with_no_scored_piece_goes_last():
    assert reranked({"b:0": 0.1}, ["a", "b"]) == ["b", "a"]


def test_the_smaller_pool_keeps_only_its_own_pieces():
    assert within({"a:0": 0.9, "b:0": 0.5, "b:1": 0.7}, ["b"]) == {"b:0": 0.5, "b:1": 0.7}


@pytest.mark.parametrize(("records", "queries"), [(0, 1), (54, 1), (100, 1), (101, 2), (178, 2), (201, 3)])
def test_each_hundred_records_is_one_billed_query(records, queries):
    assert queries_billed(records) == queries


def test_scores_compare_the_reranked_list_with_the_search_order():
    questions = [{"id": "q1", "article_ids": ["b"]}, {"id": "q2", "article_ids": ["b"]}]
    rows = [
        {"question_id": "q1", "candidates": ["a", "b", "c"], "scores": {"a:0": 0.1, "b:0": 0.9, "c:0": 0.2},
         "records": 3, "queries": 1, "seconds": 0.2},
        {"question_id": "q2", "candidates": ["c", "a", "b"], "scores": {"a:0": 0.3, "b:0": 0.9, "c:0": 0.1},
         "records": 3, "queries": 1, "seconds": 0.4},
    ]
    result = score(CONFIG, questions, rows)
    assert result["every needed article"]["embedding"] == {1: 0, 2: 1}
    assert result["every needed article"]["reranked"] == {1: 2, 2: 2}
    assert result["B: reranked top 8 against embedding top 8"]["gained"] == []
    assert result["usd"] == 0.002
