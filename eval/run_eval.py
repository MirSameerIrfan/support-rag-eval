"""Step 3.3: ask the bot every question in a test set and score the answers.

    uv run python eval/run_eval.py --config baseline --set tune          # show the size and cost
    uv run python eval/run_eval.py --config baseline --set tune --run    # ask the questions (costs money)

Answers already in the log are never asked again, so a stopped run carries on where it left off, and a finished one
can be rescored for free. Only baseline (Step 4.2) and rephrase-off run on the final test set, once each: best is
our own pipeline and runs through own_answer.py.
"""

import argparse
import csv
import json
import sys
import time

from answer import EVAL, RUNS, ask, load_config, to_record
from google.api_core import exceptions, retry
from metrics import score, summarise

RESULTS = EVAL / "results"
SECONDS_BETWEEN_CALLS = 6.5  # the limit is 10 answers a minute
USD_PER_ANSWER = 0.008  # list price: $4 per 1,000 searches plus $4 per 1,000 advanced answers
# Google's setups allowed on the final test set, once each: its defaults (Step 4.2, Dec 22), and its tuned setup
# (Dec 28), chosen on the tuning set before the final set first ran, so best is also compared with Google at its best.
FINAL_CONFIGS = ("baseline", "rephrase-off")

ask_with_retries = retry.Retry(
    predicate=retry.if_exception_type(
        exceptions.ResourceExhausted,
        exceptions.ServiceUnavailable,
        exceptions.InternalServerError,
        exceptions.DeadlineExceeded,
    ),
    initial=15,
    maximum=60,
    timeout=600,
)(ask)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def judged_questions(questions):
    """The questions worth a first look: every unanswerable one, and the answerable ones with a hand grade.

    Judging all 200 answerable questions would cost too much. Batch 1 is left out, because the judge was built on it.
    """
    hand_graded = {grade["question_id"] for grade in read_jsonl(EVAL / "hand_grades.jsonl") if grade["batch"] > 1}
    return [question for question in questions if not question["answerable"] or question["id"] in hand_graded]


def logged_calls(run_id, config):
    """Calls already made in this run, by question. Refuses to mix two sets of settings in one run."""
    calls = read_jsonl(RUNS / f"{run_id}.jsonl")
    if any(call["config"] != config for call in calls):
        sys.exit(f"{run_id} was started with different settings. Use a new config name or --repeat number.")
    return {call["question_id"]: call for call in calls}


def ask_missing(questions, config, run_id):
    for number, question in enumerate(questions, 1):
        start = time.monotonic()
        record = ask_with_retries(question["question"], config, run_id, question["id"])
        print(f"{number}/{len(questions)} {question['id']} {record['seconds']}s", flush=True)
        if number < len(questions):
            time.sleep(max(0, SECONDS_BETWEEN_CALLS - (time.monotonic() - start)))


def write_results(run_id, rows):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"{run_id}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    (RESULTS / f"{run_id}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--set", default="tune", choices=["tune", "final"])
    parser.add_argument("--repeat", type=int, default=1, help="experiments run 3 times, because answers vary a little")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--unanswerable", action="store_true", help="only the questions the articles can't answer")
    parser.add_argument("--judged", action="store_true", help="only the questions that compare_runs.py judges")
    parser.add_argument("--run", action="store_true", help="ask the missing questions; without it nothing is spent")
    args = parser.parse_args()

    if args.set == "final" and (args.config not in FINAL_CONFIGS or args.repeat != 1):
        sys.exit(f"Only {' and '.join(FINAL_CONFIGS)} run on the final set here, once. Best runs through own_answer.py.")
    config = load_config(args.config)
    questions = read_jsonl(EVAL / "sets" / f"{args.set}.jsonl")
    if args.unanswerable:
        questions = [question for question in questions if not question["answerable"]]
    if args.judged:
        questions = judged_questions(questions)
    questions = questions[: args.limit]
    run_id = f"{args.config}_{args.set}_{args.repeat}"
    done = logged_calls(run_id, config)
    missing = [question for question in questions if question["id"] not in done]
    minutes = len(missing) * SECONDS_BETWEEN_CALLS / 60
    print(f"{run_id}: {len(questions) - len(missing)} answered, {len(missing)} to ask")
    if missing:
        print(f"about {minutes:.0f} minutes and at most ${len(missing) * USD_PER_ANSWER:.2f}")
        if not args.run:
            print("add --run to start")
            return
        ask_missing(missing, config, run_id)
        done = logged_calls(run_id, config)

    rows = [
        score(question, to_record(done[question["id"]]["response"]) | {"seconds": done[question["id"]]["seconds"]})
        for question in questions
    ]
    print(json.dumps(write_results(run_id, rows), indent=2))


if __name__ == "__main__":
    main()
