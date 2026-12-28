from scorecard import BASELINE, BEST, hand_grades, head_to_head, likely_range, scorecard

COMPARED = {
    "proper refusals (judge)": {"ours": 3, BASELINE: 2, "questions": 4, "gained": 1, "lost": 0, "sign test p": 1.0},
    "proper refusals by category": {
        "out_of_kb": {"ours": 2, BASELINE: 1, "questions": 3},
        "harmful_use": {"ours": 1, BASELINE: 1, "questions": 1},
    },
    "answerable answers opening with a gap": {"ours": 1, BASELINE: 0, "questions": 10},
    "every needed article given to the writer": {
        "ours": 8, BASELINE: 6, "questions": 10, "gained": 3, "lost": 1, "sign test p": 0.625,
    },
    "any needed article given to the writer": {"ours": 9, BASELINE: 9},
    "answers citing an expected article": {"ours": 9, BASELINE: 8},
    "usd per answer": 0.028,
    "tokens per answer": {"input": 5000, "output": 600, "thinking": 1600},
    "seconds p50, p95": {"ours": [8.0, 13.8], BASELINE: [4.6, 7.0]},
}

GRADES = [
    {"batch": 4, "run_id": BASELINE, "question_id": "q1", "verdict": "correct"},
    {"batch": 4, "run_id": BEST, "question_id": "q1", "verdict": "partial"},
    {"batch": 4, "run_id": BASELINE, "question_id": "q2", "verdict": "partial"},
    {"batch": 4, "run_id": BEST, "question_id": "q2", "verdict": "partial"},
    {"batch": 4, "run_id": BASELINE, "question_id": "q3", "verdict": "correct"},  # no pair: left out
    {"batch": 3, "run_id": "baseline_tune_1", "question_id": "q4", "verdict": "incorrect"},  # tuning set: left out
]


def test_likely_range_is_wide_for_small_samples():
    low, high = likely_range(23, 30)
    assert round(low, 2) == 0.59
    assert round(high, 2) == 0.88
    assert likely_range(230, 300)[0] > low


def test_only_final_pairs_graded_on_both_sides_count():
    assert hand_grades(GRADES) == {
        "q1": {BASELINE: "correct", BEST: "partial"},
        "q2": {BASELINE: "partial", BEST: "partial"},
    }


def test_head_to_head_counts_better_worse_and_same_for_our_pipeline():
    assert head_to_head(hand_grades(GRADES)) == (0, 1, 1)


def test_columns_put_google_first():
    text = scorecard(GRADES, COMPARED)
    assert "| Correct | 1 | 0 |" in text
    assert "| Partial | 1 | 2 |" in text
    assert "| Outside the help center | 3 | 1 | 2 |" in text
    assert "| **All** | **4** | **2** | **3** |" in text
    assert "better on 0, worse on 1 and the same on 1" in text
