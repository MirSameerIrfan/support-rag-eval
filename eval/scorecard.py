"""Step 3.4: the baseline scorecard, written to docs/scorecard.md.

    uv run python eval/scorecard.py

Correctness and refusals come from the hand grades, because no automatic grader has earned that job yet.
"""

import json
import math
from pathlib import Path

from answer import EVAL
from run_eval import USD_PER_ANSWER, read_jsonl

RUN = "baseline_tune_1"
RANDOM_BATCH = 3  # the only answerable batch picked at random, so the only one that gives a fair share
SCORECARD = Path(__file__).parents[1] / "docs" / "scorecard.md"


def likely_range(count, total, z=1.96):
    """95% range for a share (Wilson), which stays sensible for small samples."""
    share = count / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def row(name, count, total):
    low, high = likely_range(count, total)
    return f"| {name} | {count / total:.0%} | {low:.0%} to {high:.0%} | {count} of {total} |"


def scorecard(grades, results):
    correctness = [grade["verdict"] for grade in grades if grade["batch"] == RANDOM_BATCH]
    refusals = [grade["verdict"] for grade in grades if grade["verdict"].endswith("abstention")]
    found = results["answerable"]
    total = found["questions"]
    lines = [
        "# Baseline scorecard",
        "",
        (
            "These are tuning set results, used for choosing settings. The published numbers will come from the final test "
            "set, which hasn't been run."
        ),
        "",
        "## Answers, graded by hand",
        "",
        "| | Score | Likely range | Answers |",
        "| --- | --- | --- | --- |",
        row("Fully correct", correctness.count("correct"), len(correctness)),
        row("Partly correct, something important missing", correctness.count("partial"), len(correctness)),
        row("Incorrect", correctness.count("incorrect"), len(correctness)),
        row("Admits it when the articles have no answer", refusals.count("correct abstention"), len(refusals)),
        "",
        "## Search, over all answerable questions",
        "",
        "| | Score | Likely range | Questions |",
        "| --- | --- | --- | --- |",
        *(
            row(name, round(found[metric] * total), total)
            for name, metric in (
                ("A needed article in the top 5", "hit@5"),
                ("A needed article in the top 10", "hit@10"),
                ("Every needed article in the top 10", "all@10"),
            )
        ),
        "",
        "## Speed and cost",
        "",
        (
            f"- Typical answer (p50): {results['seconds_p50']:.1f} seconds. Slow answer (p95): "
            f"{results['seconds_p95']:.1f} seconds."
        ),
        f"- List price: ${USD_PER_ANSWER * 1000:.0f} per 1,000 answers.",
        (
            f"- Google's support score averages {found['support_score']:.2f}, but it doesn't reliably separate good answers "
            "from bad ones."
        ),
        "",
        "## Notes",
        "",
        "- Correctness comes from 30 questions picked at random, in the same search-result mix as all 200.",
        "- Five of the 20 refusal answers come from an earlier run with the same settings.",
        "- The automatic judges haven't passed their test yet: see `eval/results/grader_test.json`.",
    ]
    return "\n".join(lines) + "\n"


def main():
    results = json.loads((EVAL / "results" / f"{RUN}.json").read_text(encoding="utf-8"))
    text = scorecard(read_jsonl(EVAL / "hand_grades.jsonl"), results)
    SCORECARD.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
