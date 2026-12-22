"""Phase 4: show a judge the baseline's answer and an experiment's side by side, and ask which helps the customer more.

    uv run python eval/compare_pairs.py --config strict-prompt-2 --sheet    # write a blind sheet to pick winners by hand
    uv run python eval/compare_pairs.py --config strict-prompt-2            # show the cost and the agreement so far
    uv run python eval/compare_pairs.py --config strict-prompt-2 --run      # judge the missing pairs (costs money)

Pass mark, set before any result: of the 15 pairs on the sheet, the judge has to match at least 11 hand picks and pick
the opposite winner at most once.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from functools import partial

from answer import EVAL, RUNS, starting_point
from compare_graders import log_in_parallel
from compare_runs import MANY, answers, opens_with_gap, without_markers
from graders import JUDGE_MODEL, judge_pair, source_articles
from metrics import all_at
from run_eval import read_jsonl

SHEET_SIZE = 15
# Rough USD per pair. Flash doubles in price on January 1, 2027.
USD_PER_PAIR = {
    "gemini-3.8-flash": 0.012,
    "gemini-3.1-pro-preview": 0.05,
    "gemini-4-hydrogen": 0.05,
    "gemini-4-argon": 0.08,
}
PICK = re.compile(
    r"^## \d+\. .*?`(?P<id>[\w-]+)`.*?\*\*Better answer \(A, B or same\):\*\*[ ]*(?P<pick>\w*)",
    re.MULTILINE | re.DOTALL,
)


def choose_pairs(questions, before, after, seed=1):
    """Pairs where something measurable changed come first, in random order, then random others.

    Changed means that only one answer opens with a gap, or that only one search found every needed article.
    """
    order = random.Random(seed).sample(questions, len(questions))

    def differs(question):
        old, new = before[question["id"]], after[question["id"]]
        found = [all_at(MANY, record["retrieved_ids"], question["article_ids"]) for record in (old, new)]
        return opens_with_gap(old["answer"]) != opens_with_gap(new["answer"]) or found[0] != found[1]

    changed = [question for question in order if differs(question)]
    others = [question for question in order if question not in changed]
    chosen = (changed + others)[:SHEET_SIZE]
    return random.Random(seed).sample(chosen, len(chosen))


def write_sheet(path, questions, before, after, seed=1):
    if path.exists():
        sys.exit(f"{path} already exists, and it may hold your picks.")
    rng = random.Random(seed)
    key, parts = {}, ["# Which answer helps the customer more?\n\nWrite A, B or same after each pair.\n"]
    for number, question in enumerate(questions, 1):
        sides = rng.sample(["before", "after"], 2)
        key[question["id"]] = dict(zip("AB", sides, strict=True))
        shown = [without_markers({"before": before, "after": after}[side][question["id"]]["answer"]) for side in sides]
        parts.append(
            f"## {number}. {question['question']}\n\n`{question['id']}`\n\n### Answer A\n\n{indent(shown[0])}\n\n"
            f"### Answer B\n\n{indent(shown[1])}\n\n**Better answer (A, B or same):** \n\n**Why (optional):** \n\n---\n"
        )
    path.write_text("\n".join(parts), encoding="utf-8")
    path.with_suffix(".key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")


def indent(text):
    """As a quote, so headings inside an answer don't look like part of the sheet."""
    return "\n".join(f"> {line}".rstrip() for line in text.splitlines())


def read_picks(path):
    key = json.loads(path.with_suffix(".key.json").read_text(encoding="utf-8"))
    picks = {found["id"]: found["pick"].upper() for found in PICK.finditer(path.read_text(encoding="utf-8"))}
    return {i: "same" if pick == "SAME" else key[i][pick] for i, pick in picks.items() if pick in ("A", "B", "SAME")}


def agreement(hand, judge):
    both = [i for i in hand if i in judge]
    return {
        "pairs": len(both),
        "matched": sum(hand[i] == judge[i] for i in both),
        "opposite winner": sum({hand[i], judge[i]} == {"before", "after"} for i in both),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--before", help="the run to compare with, if not the config's starting point")
    parser.add_argument("--model", default=JUDGE_MODEL, choices=USD_PER_PAIR)
    parser.add_argument("--sheet", action="store_true", help="write the blind sheet and stop")
    parser.add_argument("--run", action="store_true", help="judge the missing pairs; without it nothing is spent")
    parser.add_argument(
        "--picked", action="store_true", help="only the pairs with a hand pick, to test a judge cheaply"
    )
    args = parser.parse_args()

    run_id = f"{args.config}_tune_{args.repeat}"
    before, after = answers(args.before or f"{starting_point(args.config)}_tune_1"), answers(run_id)
    tune = read_jsonl(EVAL / "sets" / "tune.jsonl")
    questions = [question for question in tune if question["answerable"] and question["id"] in after]
    sheet = RUNS / f"pairs_{run_id}.md"
    if args.sheet:
        write_sheet(sheet, choose_pairs(questions, before, after), before, after)
        print(f"wrote {sheet}")
        return

    hand = read_picks(sheet) if sheet.exists() else {}
    if args.picked:
        questions = [question for question in questions if question["id"] in hand]
    log = RUNS / f"pairs_{run_id}_{args.model}.jsonl"
    done = {result["question_id"] for result in read_jsonl(log)}
    missing = [question for question in questions if question["id"] not in done]
    if missing:
        print(f"{len(missing)} pairs to judge, about ${len(missing) * USD_PER_PAIR[args.model]:.2f} with {args.model}")
        if args.run:
            jobs = {}
            for question in missing:
                old, new = before[question["id"]], after[question["id"]]
                articles = source_articles(question, [*old["cited_ids"], *new["cited_ids"]])
                jobs[question["id"]] = partial(judge_pair, question, articles, old["answer"], new["answer"], args.model)
            log_in_parallel(jobs, log)
    judge = {result["question_id"]: result["better"] for result in read_jsonl(log)}
    if len(hand) < SHEET_SIZE:
        print(f"{len(judge)} pairs judged. The winners stay hidden until all {SHEET_SIZE} hand picks are in.")
        return
    print(json.dumps({"judge": Counter(judge.values()), "by hand": Counter(hand.values())} | agreement(hand, judge)))


if __name__ == "__main__":
    main()
