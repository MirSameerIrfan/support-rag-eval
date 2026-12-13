"""Step 3.2: do the automatic graders agree with the hand grades?

    uv run python eval/compare_graders.py          # show the size and cost
    uv run python eval/compare_graders.py --run    # grade the 50 answers (costs money)

Grades are logged to eval/runs/, so a stopped run carries on, and a finished one can be compared again for free.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from answer import EVAL, RUNS, to_record
from graders import article_text, check_grounding, judge, judge_prompt
from run_eval import read_jsonl

HTML = Path(__file__).parents[1] / "data" / "html"
GRADES_LOG = RUNS / "grader_test.jsonl"
GOOD = {"correct", "correct abstention"}

# List prices in USD, read 2026-12-13. The judge's price doubles on January 1, 2027.
JUDGE_INPUT, JUDGE_OUTPUT = 0.75 / 1e6, 3.75 / 1e6
GROUNDING_PER_CHARACTER = 0.00075 / 1000
OUTPUT_TOKENS_GUESS = 300  # the first 50 averaged 282


def load_cases():
    questions = {question["id"]: question for question in read_jsonl(EVAL / "sets" / "tune.jsonl")}
    cases = []
    for grade in read_jsonl(EVAL / "hand_grades.jsonl"):
        question = questions[grade["question_id"]]
        calls = {call["question_id"]: call for call in read_jsonl(RUNS / f"{grade['run_id']}.jsonl")}
        cited = to_record(calls[question["id"]]["response"])["cited_ids"]
        needed = dict.fromkeys([*question["article_ids"], *cited])
        articles = [article_text((HTML / f"{i}.html").read_text(encoding="utf-8")) for i in needed]
        cases.append({"grade": grade, "question": question, "articles": articles})
    return cases


def estimate(cases):
    characters = sum(len(judge_prompt(c["question"], c["articles"], c["grade"]["bot_answer"])) for c in cases)
    judge_usd = characters / 4 * JUDGE_INPUT + len(cases) * OUTPUT_TOKENS_GUESS * JUDGE_OUTPUT
    compared = sum(
        2 * (len(c["grade"]["bot_answer"]) + len(c["question"]["answer"])) for c in cases if c["question"]["answerable"]
    )
    return judge_usd, compared * GROUNDING_PER_CHARACTER


def grade_missing(cases):
    for case in cases:
        question, answer = case["question"], case["grade"]["bot_answer"]
        result = {"question_id": question["id"], "judge": judge(question, case["articles"], answer)}
        if question["answerable"]:
            result["check_grounding"] = check_grounding(question, answer)
        with GRADES_LOG.open("a", encoding="utf-8") as log:
            log.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"{question['id']}: hand {case['grade']['verdict']}, judge {result['judge']['verdict']}", flush=True)


def kappa(pairs):
    """Agreement beyond what guessing would give: 0 is no better than chance, 1 is perfect."""
    total = len(pairs)
    agreed = sum(a == b for a, b in pairs) / total
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[label] * second[label] for label in first) / total**2
    return 1.0 if chance == 1 else round((agreed - chance) / (1 - chance), 2)


def chance_good_scores_higher(good, bad):
    """Pick one good and one bad answer at random: how often does the good one score higher? 0.5 is a coin flip."""
    return round(sum((a > b) + 0.5 * (a == b) for a in good for b in bad) / (len(good) * len(bad)), 2)


def report(cases, results):
    def judge_agreement(selected):
        pairs = [(c["grade"]["verdict"], results[c["question"]["id"]]["judge"]["verdict"]) for c in selected]
        good = [(a in GOOD, b in GOOD) for a, b in pairs]
        return {
            "answers": len(pairs),
            "same verdict": sum(a == b for a, b in pairs),
            "same good or bad": sum(a == b for a, b in good),
            "kappa, good or bad": kappa(good),
        }

    answerable = [c for c in cases if c["question"]["answerable"]]
    summary = {
        "judge, all": judge_agreement(cases),
        "judge, answerable": judge_agreement(answerable),
        "judge, unanswerable": judge_agreement([c for c in cases if not c["question"]["answerable"]]),
        # The grading rules were written after the first 20, so the later 30 are the fairer test.
        "judge, later 30": judge_agreement([c for c in cases if c["grade"]["run_id"] != "smoke-baseline"]),
    }
    for metric in ("correctness", "completeness"):
        scores = {
            is_good: [
                results[c["question"]["id"]]["check_grounding"][metric]
                for c in answerable
                if (c["grade"]["verdict"] in GOOD) == is_good
            ]
            for is_good in (True, False)
        }
        summary[f"check grounding {metric}, good scores higher"] = chance_good_scores_higher(
            scores[True], scores[False]
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="grade the missing answers; without it nothing is spent")
    args = parser.parse_args()
    cases = load_cases()
    done = {result["question_id"] for result in read_jsonl(GRADES_LOG)}
    missing = [case for case in cases if case["question"]["id"] not in done]
    print(f"{len(cases) - len(missing)} graded, {len(missing)} to grade")
    if missing:
        judge_usd, grounding_usd = estimate(missing)
        print(f"about ${judge_usd:.2f} for the Gemini judge and ${grounding_usd:.2f} for Check Grounding")
        if not args.run:
            print("add --run to start")
            return
        grade_missing(missing)
    results = {result["question_id"]: result for result in read_jsonl(GRADES_LOG)}
    summary = json.dumps(report(cases, results), indent=2)
    (EVAL / "results" / "grader_test.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
