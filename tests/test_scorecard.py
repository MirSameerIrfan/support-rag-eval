from scorecard import likely_range, scorecard


def test_likely_range_is_wide_for_small_samples():
    low, high = likely_range(23, 30)
    assert round(low, 2) == 0.59
    assert round(high, 2) == 0.88
    assert likely_range(230, 300)[0] > low


def test_only_the_random_batch_counts_towards_correctness():
    grades = [
        {"batch": 2, "verdict": "incorrect"},
        {"batch": 3, "verdict": "correct"},
        {"batch": 3, "verdict": "partial"},
        {"batch": 1, "verdict": "failed abstention"},
        {"batch": 2, "verdict": "correct abstention"},
    ]
    answerable = {"questions": 200, "hit@5": 0.59, "hit@10": 0.8, "all@10": 0.735, "support_score": 0.679}
    text = scorecard(grades, {"answerable": answerable, "seconds_p50": 4.77, "seconds_p95": 7.23})
    assert "| Fully correct | 50% |" in text
    assert "| Incorrect | 0% |" in text
    assert "| Admits it when the articles have no answer | 50% |" in text
