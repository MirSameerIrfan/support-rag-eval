import follow_ups
import yaml
from run_eval import read_jsonl

QUESTIONS = {q["id"]: q for q in read_jsonl(follow_ups.EVAL / "sets" / "tune.jsonl")}


def test_every_test_conversation_points_at_an_answerable_tuning_question():
    cases = yaml.safe_load(follow_ups.CASES.read_text(encoding="utf-8"))
    assert len({case["same_as"] for case in cases}) == len(cases) == 20
    assert all(QUESTIONS[case["same_as"]]["answerable"] for case in cases)


def test_the_score_compares_the_three_searches_and_applies_the_pass_mark():
    cases = [{"same_as": f"q{n}", "follow_up": f"typed {n}"} for n in range(6)]
    questions = {f"q{n}": {"question": f"original {n}", "article_ids": [f"a{n}"]} for n in range(6)}
    rewritten = {f"q{n}": f"rewritten {n}" for n in range(6)}

    def search(queries):
        """The original question always works, the rewrite misses the last one, and the typed one only finds the first."""
        return [[f"a{q[-1]}"] if q.startswith("original") or q in ("typed 0", *list(rewritten.values())[:5]) else ["x"]
                for q in queries]

    result = follow_ups.score(cases, rewritten, questions, search)
    assert result["every needed article in the top 8"] == {"as typed": 1, "rewritten": 5, "the tuning question": 6}
    assert list(result["passed"].values()) == [True, True]
    assert result["missed after rewriting"] == ["q5"]
