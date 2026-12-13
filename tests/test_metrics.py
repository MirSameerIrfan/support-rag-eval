import pytest
from metrics import all_at, citation_accuracy, hit_at, lowest_claim_score, score, summarise

FOUND = ["a", "b", "c", "d", "e", "f"]


@pytest.mark.parametrize(
    ("needed", "hit", "everything"),
    [(["b"], True, True), (["a", "f"], True, False), (["f"], False, False)],
)
def test_retrieval_at_5(needed, hit, everything):
    assert hit_at(5, FOUND, needed) is hit
    assert all_at(5, FOUND, needed) is everything


@pytest.mark.parametrize(
    ("cited", "expected"),
    [(["a"], 1.0), (["a", "x", "y", "z"], 0.25), ([], None)],
)
def test_citation_accuracy(cited, expected):
    assert citation_accuracy(cited, ["a", "b"]) == expected


@pytest.mark.parametrize(
    ("scores", "expected"),
    [([0.9, 0.04, 0.95], 0.04), ([None, 0.7], 0.7), ([None], None)],
)
def test_lowest_claim_score(scores, expected):
    assert lowest_claim_score([{"support_score": value} for value in scores]) == expected


def row(question_id, article_ids, retrieved_ids, seconds):
    question = {
        "id": question_id,
        "category": "standard",
        "answerable": bool(article_ids),
        "article_ids": article_ids,
    }
    record = {
        "retrieved_ids": retrieved_ids,
        "cited_ids": retrieved_ids[:1],
        "searches": ["q"],
        "support_score": 0.5,
        "claims": [],
        "skipped_reasons": [],
        "seconds": seconds,
    }
    return score(question, record)


def test_summary_keeps_unanswerable_questions_out_of_retrieval():
    summary = summarise([row("1", ["a"], ["a"], 2), row("2", ["a", "b"], ["b"], 4), row("3", [], ["x"], 6)])
    assert summary["answerable"]["questions"] == 2
    assert summary["answerable"]["hit@5"] == 1
    assert summary["answerable"]["all@5"] == 0.5
    assert summary["multi_article"] == {"questions": 1, "hit@5": 1, "all@5": 0, "hit@10": 1, "all@10": 0}
    assert summary["unanswerable"]["questions"] == 1
    assert summary["seconds_p50"] == 4
