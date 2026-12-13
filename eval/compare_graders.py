"""Step 3.2: do the automatic graders agree with the hand grades?

    uv run python eval/compare_graders.py                                   # compare the grades so far, for free
    uv run python eval/compare_graders.py --grader gemini-3.8-flash --run   # grade what's missing (costs money)

Grades are logged to eval/runs/, so a stopped run carries on where it left off.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from answer import EVAL, RUNS, to_record
from graders import article_text, check_grounding, judge_correctness, judge_refusal
from run_eval import read_jsonl

HTML = Path(__file__).parents[1] / "data" / "html"
GOOD = {"correct", "correct abstention"}

# Rough USD per answer, measured on the 50 hand-graded ones. Flash doubles in price on January 1, 2027.
GRADERS = {"gemini-3.8-flash": 0.02, "gemini-3.1-pro-preview": 0.07, "check-grounding": 0.004}


def log_path(grader):
    return RUNS / f"grader_test_{grader}.jsonl"


def load_cases():
    questions = {question["id"]: question for question in read_jsonl(EVAL / "sets" / "tune.jsonl")}
    cases = []
    for grade in read_jsonl(EVAL / "hand_grades.jsonl"):
        question = questions[grade["question_id"]]
        calls = {call["question_id"]: call for call in read_jsonl(RUNS / f"{grade['run_id']}.jsonl")}
        cited = to_record(calls[question["id"]]["response"])["cited_ids"]
        needed = dict.fromkeys([*question["article_ids"], *cited])
        articles = [article_text((HTML / f"{i}.html").read_text(encoding="utf-8")) for i in needed]
        cases.append({"id": question["id"], "grade": grade, "question": question, "articles": articles})
    return cases


def grade(grader, case):
    question, answer = case["question"], case["grade"]["bot_answer"]
    if grader == "check-grounding":
        return check_grounding(question, answer)
    judge = judge_correctness if question["answerable"] else judge_refusal
    return judge(question, case["articles"], answer, grader)


def can_grade(grader, case):
    return case["question"]["answerable"] or grader != "check-grounding"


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


def agreement(cases, results):
    """The two mistakes a judge can make, counted apart: letting a flawed answer pass, and failing a good one."""
    pairs = [(case["grade"]["verdict"] in GOOD, results[case["id"]]["verdict"] in GOOD) for case in cases]
    judged_good = [judge for hand, judge in pairs if hand]
    judged_flawed = [judge for hand, judge in pairs if not hand]
    return {
        "answers": len(pairs),
        "flawed answers caught": f"{judged_flawed.count(False)} of {len(judged_flawed)}",
        "good answers wrongly failed": f"{judged_good.count(False)} of {len(judged_good)}",
        "kappa": kappa(pairs),
    }


def report(grader, cases, results):
    cases = [case for case in cases if case["id"] in results]
    answerable = [case for case in cases if case["question"]["answerable"]]
    if grader == "check-grounding":
        return {
            f"{metric}, how often a good answer scores higher": chance_good_scores_higher(
                *(
                    [results[c["id"]][metric] for c in answerable if (c["grade"]["verdict"] in GOOD) == is_good]
                    for is_good in (True, False)
                )
            )
            for metric in ("correctness", "completeness")
        }
    groups = {
        # The correctness prompts were written against the first batch, so only the second is a fair test of them.
        "correctness, first batch": [c for c in answerable if c["grade"]["run_id"] == "smoke-baseline"],
        "correctness, second batch": [c for c in answerable if c["grade"]["run_id"] != "smoke-baseline"],
        "refusals": [case for case in cases if not case["question"]["answerable"]],
    }
    return {name: agreement(group, results) for name, group in groups.items() if group}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grader", choices=GRADERS, help="only this one; without it, all of them are compared")
    parser.add_argument("--run", action="store_true", help="grade the missing answers; without it nothing is spent")
    args = parser.parse_args()
    if args.run and not args.grader:
        parser.error("--run needs --grader")

    cases = load_cases()
    summary = {}
    for grader, usd in GRADERS.items():
        done = {result["question_id"]: result for result in read_jsonl(log_path(grader))}
        missing = [case for case in cases if case["id"] not in done and can_grade(grader, case)]
        if missing and args.grader in (None, grader):
            print(f"{grader}: {len(missing)} answers left to grade, about ${len(missing) * usd:.2f}")
        if args.run and args.grader == grader:
            for case in missing:
                result = {"question_id": case["id"]} | grade(grader, case)
                with log_path(grader).open("a", encoding="utf-8") as log:
                    log.write(json.dumps(result, ensure_ascii=False) + "\n")
                done[case["id"]] = result
                print(f"{case['id']} graded", flush=True)
        if done:
            summary[grader] = report(grader, cases, done)
    text = json.dumps(summary, indent=2)
    (EVAL / "results" / "grader_test.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
