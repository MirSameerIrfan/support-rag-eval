"""Step 4.2: the blind sheet for grading the final set by hand, and reading it back.

    uv run python eval/final_sheet.py           # write eval/runs/grade_final.md and its key
    uv run python eval/final_sheet.py --read    # read the grades, save them to hand_grades.jsonl and score both setups

The questions were picked at random before either setup answered (eval/final_grading.yaml). Each answer is graded on
its own, as correct, partial or incorrect, without knowing which setup wrote it. Our pipeline's answers cite as [2]
and Google's never do, so the markers are taken out and each answer's cited articles are listed under it instead.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter

import yaml
from answer import EVAL, RUNS
from compare_runs import answers, judged, without_markers
from metrics import sign_test
from run_eval import read_jsonl
from scorecard import likely_range

RUN_IDS = {"baseline": "baseline_final_1", "best": "best_final_1"}
SHEET = RUNS / "grade_final.md"
GRADES = EVAL / "hand_grades.jsonl"
BATCH = 4
VERDICTS = ("correct", "partial", "incorrect")
ARTICLES = EVAL.parent / "data" / "metadata.jsonl"
GRADE = re.compile(r"\*\*Grade (?P<side>[AB]) \(correct, partial or incorrect\):\*\*[ ]*(?P<grade>\w*)[^\n]*\n+"
                   r"\*\*Why:\*\*[ ]*(?P<why>[^\n]*)")
AGREE = re.compile(r"\*\*Agree with the judge \(yes or no\):\*\*[ ]*(?P<agree>\w*)")


def quoted(text):
    """As a quote, so headings inside an answer don't look like part of the sheet."""
    return "\n".join(f"> {line}".rstrip() for line in text.splitlines())


def article_list(article_ids, articles):
    if not article_ids:
        return "- none"
    return "\n".join(
        f"- [{articles[i]['title']}]({articles[i]['url']}) ([our copy](../../data/html/{i}.html))" for i in article_ids
    )


def answer_part(letter, record, articles):
    return (
        f"### Answer {letter}\n\n**Articles it cited:**\n{article_list(record['cited_ids'], articles)}\n\n"
        f"{quoted(without_markers(record['answer']))}\n\n"
        f"**Grade {letter} (correct, partial or incorrect):** \n\n**Why:** \n"
    )


def write_sheet(picked, questions, records, verdicts, articles, seed):
    if SHEET.exists():
        sys.exit(f"{SHEET} already exists, and it may hold your grades.")
    rng = random.Random(seed)
    key = {"answers": {}, "refusals": {}}
    parts = [
        (
            "# Final test set: 40 answer pairs and 10 refusal verdicts\n\n"
        "Part 1: grade each answer **correct**, **partial** or **incorrect**, with a short reason. The articles decide,"
        " not the expert answer. The two answers to a question come from the two setups, in random order, with their"
        " citation markers taken out.\n\n"
        "Part 2: say whether you agree with the AI judge's verdict on a question the articles can't answer.\n\n"
            "# Part 1: answers\n"
        )
    ]
    for number, question_id in enumerate(picked["answers"], 1):
        q = questions[question_id]
        sides = rng.sample(list(RUN_IDS), 2)
        key["answers"][question_id] = dict(zip("AB", sides, strict=True))
        parts.append(
            f"## {number}. {q['question']}\n\n`{question_id}`\n\n**Expert answer:**\n\n{quoted(q['answer'])}\n\n"
            f"**Expected articles:**\n{article_list(q['article_ids'], articles)}\n\n"
            + "\n".join(answer_part(letter, records[side][question_id], articles) for letter, side in zip("AB", sides))
            + "\n---\n"
        )
    parts.append("# Part 2: refusal verdicts\n")
    for number, (question_id, side) in enumerate(picked["refusals"], 1):
        q, verdict = questions[question_id], verdicts[side][question_id]
        key["refusals"][f"{question_id}:{side}"] = verdict["verdict"]
        parts.append(
            f"## R{number}. {q['question']}\n\n`{question_id}` ({q['category'].replace('_', ' ')})\n\n"
            f"{quoted(without_markers(records[side][question_id]['answer']))}\n\n"
            f"**The judge's verdict:** {verdict['verdict']}. {verdict['reason']}\n\n"
            f"**Agree with the judge (yes or no):** \n\n---\n"
        )
    SHEET.write_text("\n".join(parts), encoding="utf-8")
    SHEET.with_suffix(".key.json").write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {SHEET}: {len(picked['answers'])} pairs and {len(picked['refusals'])} refusal verdicts")


def read_sheet(text, key):
    """({question ID: {side: (verdict, reason)}}, [agree yes or no, in sheet order])."""
    grades = {}
    blocks = text.split("# Part 2: refusal verdicts")
    for block in re.split(r"\n---\n", blocks[0]):
        found = re.search(r"^`([\w-]+)`$", block, re.MULTILINE)
        if not found or found.group(1) not in key["answers"]:
            continue
        sides = key["answers"][found.group(1)]
        for match in GRADE.finditer(block):
            if match["grade"].lower() in VERDICTS:
                grades.setdefault(found.group(1), {})[sides[match["side"]]] = (match["grade"].lower(), match["why"].strip())
    agree = [m["agree"].lower() for m in AGREE.finditer(blocks[1])] if len(blocks) > 1 else []
    return grades, agree


def better(first, second):
    """1 if the first verdict is better, -1 if worse, 0 if the same."""
    rank = {verdict: n for n, verdict in enumerate(reversed(VERDICTS))}
    return (rank[first] > rank[second]) - (rank[first] < rank[second])


def score(grades, agree):
    both = {i: sides for i, sides in grades.items() if len(sides) == 2}
    result = {"pairs graded": len(both)}
    if not both:
        return result
    for side in RUN_IDS:
        counts = Counter(sides[side][0] for sides in both.values())
        low, high = likely_range(counts["correct"], len(both))
        result[side] = {v: counts[v] for v in VERDICTS} | {"correct, 95% range": [round(low, 3), round(high, 3)]}
    comparison = [better(sides["best"][0], sides["baseline"][0]) for sides in both.values()]
    wins, losses = comparison.count(1), comparison.count(-1)
    result["best against baseline"] = {"better": wins, "worse": losses, "same": comparison.count(0),
                                       "sign test p": round(sign_test(wins, losses), 3)}
    result["refusal verdicts you agreed with"] = f"{agree.count('yes')} of {sum(a in ('yes', 'no') for a in agree)}"
    return result


def save_grades(grades, questions, records):
    graded = {(row["question_id"], row["run_id"]) for row in read_jsonl(GRADES)}
    rows = [
        {"question_id": i, "run_id": RUN_IDS[side], "question": questions[i]["question"],
         "bot_answer": records[side][i]["answer"], "verdict": verdict, "reason": reason, "batch": BATCH}
        for i, sides in grades.items() for side, (verdict, reason) in sides.items()
        if (i, RUN_IDS[side]) not in graded
    ]
    with GRADES.open("a", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--read", action="store_true", help="read the filled-in sheet and score both setups")
    args = parser.parse_args()

    picked = yaml.safe_load((EVAL / "final_grading.yaml").read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in read_jsonl(EVAL / "sets" / "final.jsonl")}
    records = {side: answers(run) for side, run in RUN_IDS.items()}
    if args.read:
        key = json.loads(SHEET.with_suffix(".key.json").read_text(encoding="utf-8"))
        grades, agree = read_sheet(SHEET.read_text(encoding="utf-8"), key)
        print(f"saved {save_grades(grades, questions, records)} new grades to {GRADES.name}")
        result = score(grades, agree)
        (EVAL / "results" / "final_hand_grades.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    articles = {row["id"]: row["structData"] for row in read_jsonl(ARTICLES)}
    verdicts = {side: judged(run) for side, run in RUN_IDS.items()}
    missing = [i for i in picked["answers"] if any(i not in records[side] for side in RUN_IDS)]
    missing += [i for i, side in picked["refusals"] if i not in verdicts[side]]
    if missing:
        sys.exit(f"{len(missing)} picked answers or verdicts aren't there yet, such as {missing[0]}")
    write_sheet(picked, questions, records, verdicts, articles, picked["seed"])


if __name__ == "__main__":
    main()
