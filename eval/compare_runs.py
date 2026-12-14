"""Phase 4: judge an experiment's answers and compare them with the baseline's.

    uv run python eval/compare_runs.py --config strict-prompt          # show the cost and the comparison so far
    uv run python eval/compare_runs.py --config strict-prompt --run    # judge what's missing (costs money)

Both runs are graded by the same judge, so its habits affect both sides. It is for comparing setups only: it hasn't
earned the right to give an accuracy number. Verdicts are logged to eval/runs/, so a stopped run carries on.
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from answer import EVAL, RUNS, to_record
from compare_graders import GOOD, GRADERS
from graders import JUDGE_MODEL, gemini, judge_correctness, judge_refusal, source_articles
from run_eval import RESULTS, read_jsonl

AT_ONCE = 5
BASELINE = "baseline_tune_1"

# Spots answers that open by saying the articles fall short. It's a prompt to go and read them, not a grade.
GAP = re.compile(
    r"\bno (direct |specific |explicit )*(information|mention|method|option|instructions?|details?|steps?|way)\b"
    r"|\b(sources|articles|documents|documentation)( \w+)? (do|does)(n't| not)\b"
    r"|\bnot (mentioned|covered|specified|addressed)\b"
    r"|\b(can't|cannot|unable to|don't have) (\w+ )?(check|see|access|verify|view|tell|find)\b",
    re.IGNORECASE,
)


def opens_with_gap(answer):
    return bool(GAP.search(" ".join(answer.split())[:250].replace("’", "'")))


def answers(run_id):
    return {call["question_id"]: to_record(call["response"]) for call in read_jsonl(RUNS / f"{run_id}.jsonl")}


def judged(run_id):
    return {result["question_id"]: result for result in read_jsonl(RUNS / f"judged_{run_id}.jsonl")}


def judge(question, record):
    grade = judge_correctness if question["answerable"] else judge_refusal
    return {"question_id": question["id"]} | grade(
        question, source_articles(question, record["cited_ids"]), record["answer"]
    )


def judge_missing(run_id, questions, records):
    gemini()  # made once here, because threads that each make their own client close each other's
    failed = 0
    with ThreadPoolExecutor(AT_ONCE) as pool, (RUNS / f"judged_{run_id}.jsonl").open("a", encoding="utf-8") as log:
        jobs = {pool.submit(judge, question, records[question["id"]]): question["id"] for question in questions}
        for number, job in enumerate(as_completed(jobs), 1):
            if error := job.exception():
                failed += 1
                print(f"{jobs[job]} failed: {type(error).__name__}: {str(error)[:200]}", flush=True)
                continue
            log.write(json.dumps(job.result(), ensure_ascii=False) + "\n")
            log.flush()
            print(f"{number}/{len(jobs)} {run_id} {jobs[job]} judged", flush=True)
    if failed:
        print(f"{failed} failed. Run the same command again to retry them.")


def changes(before, after):
    """Compare yes/no results question by question, over the questions that have both."""
    both = [i for i in before if i in after]
    return {
        "questions": len(both),
        "before": sum(before[i] for i in both),
        "after": sum(after[i] for i in both),
        "gained": [i for i in both if after[i] and not before[i]],
        "lost": [i for i in both if before[i] and not after[i]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--run", action="store_true", help="judge the missing answers; without it nothing is spent")
    args = parser.parse_args()

    questions = {question["id"]: question for question in read_jsonl(EVAL / "sets" / "tune.jsonl")}
    # Judging all 200 answerable questions would cost too much, so it sticks to the ones that also have a hand grade.
    hand_graded = {grade["question_id"] for grade in read_jsonl(EVAL / "hand_grades.jsonl") if grade["batch"] > 1}
    run_id = f"{args.config}_tune_{args.repeat}"
    records = {name: answers(name) for name in (BASELINE, run_id)}
    asked = [question for question in questions.values() if all(question["id"] in done for done in records.values())]
    to_judge = [question for question in asked if not question["answerable"] or question["id"] in hand_graded]

    for name, done in records.items():
        missing = [question for question in to_judge if question["id"] not in judged(name)]
        if missing:
            print(f"{name}: {len(missing)} answers to judge, at most ${len(missing) * GRADERS[JUDGE_MODEL]:.2f}")
            if args.run:
                judge_missing(name, missing, done)

    def verdicts(name, *, answerable):
        results = judged(name)
        return {
            question["id"]: results[question["id"]]["verdict"] in GOOD
            for question in to_judge
            if question["answerable"] == answerable and question["id"] in results
        }

    def gaps(name):
        return {q["id"]: opens_with_gap(records[name][q["id"]]["answer"]) for q in asked if q["answerable"]}

    summary = {
        "proper refusals, unanswerable questions": changes(*(verdicts(n, answerable=False) for n in records)),
        "correct, answerable questions": changes(*(verdicts(n, answerable=True) for n in records)),
        "opens by saying the articles fall short, answerable questions": changes(*(gaps(n) for n in records)),
    }
    text = json.dumps(summary, indent=2)
    (RESULTS / f"{run_id}_vs_{BASELINE}.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
