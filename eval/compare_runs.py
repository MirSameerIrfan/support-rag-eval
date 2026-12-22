"""Phase 4: compare an experiment's answers with those of its starting point, question by question.

    uv run python eval/compare_runs.py --config strict-prompt          # show the cost and the comparison so far
    uv run python eval/compare_runs.py --config strict-prompt --run    # judge the refusals that are missing (costs money)

Search scores are free. The judge is only paid for refusals, where it matched the hand grades on 19 of 20. Add
--correctness to judge the 45 hand-graded answerable questions too, though no judge has passed that test.

Both runs are graded by the same judge, with the checklist it wrote for the baseline, so both answers are marked on the
same points. It is for comparing setups only: it hasn't earned the right to give an accuracy number. Verdicts are logged
to eval/runs/, so a stopped run carries on.
"""

import argparse
import json
import re
from functools import partial

from answer import EVAL, RUNS, starting_point, to_record
from compare_graders import GOOD, GRADERS, log_in_parallel
from graders import JUDGE_MODEL, judge_correctness, judge_refusal, source_articles
from metrics import all_at, hit_at
from run_eval import RESULTS, judged_questions, read_jsonl

# The first baseline run. Its checklists are reused to judge correctness, whatever an experiment is compared with.
BASELINE = "baseline_tune_1"

# More than any config can return, since max_results is at most 25.
MANY = 100

# Spots answers that open by saying the articles fall short. It's a prompt to go and read them, not a grade.
GAP = re.compile(
    r"\bno (direct |specific |explicit )*(information|mention|method|option|instructions?|details?|steps?|way)\b"
    r"|\b(sources|articles|documents|documentation)( \w+)? (do|does)(n't| not)\b"
    r"|\bnot (mentioned|covered|specified|addressed)\b"
    r"|\b(can't|cannot|unable to|don't have) (\w+ )?(check|see|access|verify|view|tell|find)\b",
    re.IGNORECASE,
)


# Citation markers like [2] or [1, 3]. Our own pipeline writes them and Google's never does, so a blind sheet takes
# them out: they would show which setup wrote an answer.
MARKERS = re.compile(r"\s?\[\d+(?:\s*,\s*\d+)*\]")


def without_markers(answer):
    return MARKERS.sub("", answer)


def opens_with_gap(answer):
    return bool(GAP.search(" ".join(answer.split())[:250].replace("’", "'")))


def answers(run_id):
    """{question ID: record}. Our own pipeline (own_answer.py) logs the record itself; Google's answers are rebuilt."""
    return {
        call["question_id"]: call["record"] if "record" in call else to_record(call["response"])
        for call in read_jsonl(RUNS / f"{run_id}.jsonl")
    }


def judged(run_id):
    return {result["question_id"]: result for result in read_jsonl(RUNS / f"judged_{run_id}.jsonl")}


def judge(question, record, baseline=None):
    case = question, source_articles(question, record["cited_ids"]), record["answer"]
    return judge_correctness(*case, plan=baseline) if question["answerable"] else judge_refusal(*case)


def judge_missing(run_id, questions, records):
    plans = {} if run_id == BASELINE else judged(BASELINE)
    jobs = {q["id"]: partial(judge, q, records[q["id"]], plans.get(q["id"])) for q in questions}
    log_in_parallel(jobs, RUNS / f"judged_{run_id}.jsonl")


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


def share_covered(results):
    """Share of checklist items the judge ticked. Steadier than its verdict, which can differ for identical ticks."""
    ticks = [check["status"] == "covered" for result in results for check in result["checks"]]
    return round(sum(ticks) / len(ticks), 3) if ticks else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--run", action="store_true", help="judge the missing answers; without it nothing is spent")
    parser.add_argument("--correctness", action="store_true", help="also judge answerable questions (unreliable)")
    args = parser.parse_args()

    questions = {question["id"]: question for question in read_jsonl(EVAL / "sets" / "tune.jsonl")}
    run_id = f"{args.config}_tune_{args.repeat}"
    against = f"{starting_point(args.config)}_tune_1"
    records = {name: answers(name) for name in (against, run_id)}
    asked = [question for question in questions.values() if all(question["id"] in done for done in records.values())]
    comparable = judged_questions(asked)
    to_judge = [question for question in comparable if args.correctness or not question["answerable"]]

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
            for question in comparable
            if question["answerable"] == answerable and question["id"] in results
        }

    def covered(name):
        results = judged(name)
        return share_covered(results[q["id"]] for q in comparable if q["answerable"] and q["id"] in results)

    def found(name, measure, *, k=10, multi_article=False):
        """With k=None, counts every article the bot was given, however many results the config asks for."""
        return {
            q["id"]: measure(k or MANY, records[name][q["id"]]["retrieved_ids"], q["article_ids"])
            for q in asked
            if q["answerable"] and (len(q["article_ids"]) > 1 or not multi_article)
        }

    def articles_seen(name):
        counts = [len(records[name][q["id"]]["retrieved_ids"]) for q in asked]
        return round(sum(counts) / len(counts), 2)

    def searches(name):
        counts = [len(records[name][q["id"]]["searches"]) for q in asked]
        return round(sum(counts) / len(counts), 2)

    def skipped(name):
        return {q["id"]: bool(records[name][q["id"]]["skipped_reasons"]) for q in asked if q["answerable"]}

    def gaps(name):
        return {q["id"]: opens_with_gap(records[name][q["id"]]["answer"]) for q in asked if q["answerable"]}

    summary = {
        "a needed article in the top 10": changes(*(found(n, hit_at) for n in records)),
        "every needed article in the top 10": changes(*(found(n, all_at) for n in records)),
        "every needed article in the top 10, multi-article questions": changes(
            *(found(n, all_at, multi_article=True) for n in records)
        ),
        "every needed article among all the bot sees": changes(*(found(n, all_at, k=None) for n in records)),
        "every needed article among all the bot sees, multi-article questions": changes(
            *(found(n, all_at, k=None, multi_article=True) for n in records)
        ),
        "articles the bot sees per question": dict(zip(("before", "after"), map(articles_seen, records), strict=True)),
        "searches per question": dict(zip(("before", "after"), map(searches, records), strict=True)),
        "proper refusals, unanswerable questions": changes(*(verdicts(n, answerable=False) for n in records)),
        "correct, answerable questions": changes(*(verdicts(n, answerable=True) for n in records)),
        "checklist items covered, answerable questions": dict(
            zip(("before", "after"), map(covered, records), strict=True)
        ),
        "opens by saying the articles fall short, answerable questions": changes(*(gaps(n) for n in records)),
        "no answer given, answerable questions": changes(*(skipped(n) for n in records)),
    }
    # Leave out measures with nothing to compare, such as correctness when only refusals were judged.
    summary = {
        name: values
        for name, values in summary.items()
        if not (values.get("questions") == 0 or None in values.values())
    }
    text = json.dumps(summary, indent=2)
    (RESULTS / f"{run_id}_vs_{against}.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
