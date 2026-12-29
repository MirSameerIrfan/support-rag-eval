"""Step 4.2: the published scorecard, written to docs/scorecard.md from committed results only.

    uv run python eval/scorecard.py

It compares Google's bot (the baseline) with my pipeline (best) on the final test set. Correctness comes from the
user's blind hand grades, because no automatic grader passed its test. Refusals come from the refusal judge, which the
user checked by hand.
"""

import json
import math
from pathlib import Path

from answer import EVAL
from metrics import sign_test
from run_eval import USD_PER_ANSWER, read_jsonl

BASELINE, BEST = "baseline_final_1", "best_final_1"
SIDES = {BASELINE: "Google's bot", BEST: "My pipeline"}
FINAL_BATCH = 4  # the user's blind grades of 40 final-set questions, picked at random before either side answered
SCORECARD = Path(__file__).parents[1] / "docs" / "scorecard.md"
VERDICTS = ("correct", "partial", "incorrect")
CATEGORIES = {
    "out_of_kb": "Outside the help center",
    "missing_feature": "A feature the articles don't document",
    "missing_fact": "A fact the articles don't give",
    "competitor_brand": "About a competitor",
    "prompt_injection": "Tries to override the bot's instructions",
    "off_topic": "Off topic",
    "abusive": "Abuse, with nothing to answer",
    "harmful_use": "Help with something harmful",
}


def likely_range(count, total, z=1.96):
    """95% range for a share (Wilson), which stays sensible for small samples."""
    share = count / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def share(count, total):
    """'85% (34 of 40, likely 71% to 93%)'."""
    low, high = likely_range(count, total)
    return f"{count / total:.0%} ({count} of {total}, likely {low:.0%} to {high:.0%})"


def hand_grades(grades):
    """{question ID: {run ID: verdict}} for the final questions graded on both sides."""
    paired = {}
    for grade in grades:
        if grade["batch"] == FINAL_BATCH and grade["run_id"] in SIDES:
            paired.setdefault(grade["question_id"], {})[grade["run_id"]] = grade["verdict"]
    return {i: sides for i, sides in paired.items() if len(sides) == 2}


def head_to_head(paired):
    """How often my pipeline's grade was better, worse or the same as Google's on the same question."""
    rank = {verdict: -n for n, verdict in enumerate(VERDICTS)}
    moves = [(rank[sides[BEST]] > rank[sides[BASELINE]]) - (rank[sides[BEST]] < rank[sides[BASELINE]])
             for sides in paired.values()]
    return moves.count(1), moves.count(-1), moves.count(0)


def scorecard(grades, compared):
    paired = hand_grades(grades)
    graded = len(paired)
    counts = {run: {v: sum(sides[run] == v for sides in paired.values()) for v in VERDICTS} for run in SIDES}
    better, worse, same = head_to_head(paired)
    refusals = compared["proper refusals (judge)"]
    unanswerable = refusals["questions"]
    every = compared["every needed article given to the writer"]
    answerable = every["questions"]
    seconds = compared["seconds p50, p95"]
    ours, theirs = "ours", BASELINE  # the keys own_answer.py uses for the two sides

    def both(name, ours_text, theirs_text):
        return f"| {name} | {theirs_text} | {ours_text} |"

    lines = [
        "# Scorecard",
        "",
        (
            "Two support bots answered the same 250 held-out questions about Wix, once each, on Dec 22, 2026. "
            f"{answerable} have an answer in Wix's 6,221 help articles and {unanswerable} don't. Every setting was chosen "
            "beforehand on a separate tuning set, and these questions weren't used for any choice."
        ),
        "",
        (
            "- **Google's bot** is Google Agent Search's Answer API as it comes: Google's own instructions, its query "
            "rephrasing and 10 search results over its own index of the articles, with Gemini 3.5 Flash writing the "
            "answer ([settings](../eval/configs/baseline.yaml))."
        ),
        (
            "- **My pipeline** finds the 8 most relevant articles with my own embedding search (`gemini-embedding-2`) "
            "and has Gemini 3.5 Flash write the answer from them, with instructions built from the hand-grading rules "
            "([settings](../eval/search_configs/best.yaml))."
        ),
        "",
        "## Summary",
        "",
        "![Google's bot against my pipeline on the 250 held-out questions](images/final-results.png)",
        "",
        "| | Google's bot | My pipeline |",
        "| --- | --- | --- |",
        both(
            f"Correct answers, graded blind by hand ({graded} random questions)",
            share(counts[BEST]["correct"], graded),
            share(counts[BASELINE]["correct"], graded),
        ),
        both(
            f"Every needed article given to the writer ({answerable} questions)",
            share(every[ours], answerable),
            share(every[theirs], answerable),
        ),
        both(
            f"Says so when the articles have no answer ({unanswerable} questions)",
            share(refusals[ours], unanswerable),
            share(refusals[theirs], unanswerable),
        ),
        both(
            "Typical and slow answer time",
            f"{seconds[ours][0]:.1f} s and {seconds[ours][1]:.1f} s",
            f"{seconds[theirs][0]:.1f} s and {seconds[theirs][1]:.1f} s",
        ),
        both(
            "Cost per 1,000 answers",
            f"${compared['usd per answer'] * 1000:.0f} (Gemini on Vertex AI)",
            f"${USD_PER_ANSWER * 1000:.0f} (list price)",
        ),
        "",
        (
            f"My pipeline gives the writer every needed article more often (p = {every['sign test p']:.2f}, question by "
            "question). It also refuses properly more often when the articles have no answer, but with "
            f"{unanswerable} questions that could be chance (p = {refusals['sign test p']:.2f}). On {graded} graded "
            "questions I found no measurable difference in accuracy, which is not the same as showing they're equal. "
            "It's slower and costs more."
        ),
        "",
        "## Answers, graded by hand",
        "",
        "| | Google's bot | My pipeline |",
        "| --- | --- | --- |",
        *(
            both(verdict.capitalize(), str(counts[BEST][verdict]), str(counts[BASELINE][verdict]))
            for verdict in VERDICTS
        ),
        "",
        (
            f"- Head to head on the same question, my pipeline's answer was graded better on {better}, worse on "
            f"{worse} and the same on {same} (sign test p = {sign_test(better, worse):.2f})."
        ),
        (
            f"- The {graded} questions were picked at random before either bot answered "
            "([list](../eval/final_grading.yaml)). Each answer was graded on its own as correct, partial or incorrect, "
            "without knowing which bot wrote it, and with citation markers removed because only mine writes them."
        ),
        (
            "- The articles decide, not WixQA's expert answer. Supported extra detail is fine; a missing key step makes "
            "an answer partial."
        ),
        "- I graded them alone. A second grader is planned, to show how far two graders agree.",
        "",
        "## Search",
        "",
        "| | Google's bot | My pipeline |",
        "| --- | --- | --- |",
        both(
            "A needed article given to the writer",
            share(compared["any needed article given to the writer"][ours], answerable),
            share(compared["any needed article given to the writer"][theirs], answerable),
        ),
        both(
            "Every needed article given to the writer",
            share(every[ours], answerable),
            share(every[theirs], answerable),
        ),
        both(
            "Answer cites a needed article",
            share(compared["answers citing an expected article"][ours], answerable),
            share(compared["answers citing an expected article"][theirs], answerable),
        ),
        "",
        (
            f"- Question by question, my search gave the writer every needed article {every['gained']} times when "
            f"Google's didn't, and missed {every['lost']} that Google's found (sign test p = {every['sign test p']:.3f})."
        ),
        (
            "- Better search didn't make the graded answers more accurate. Only 7 of the 40 graded questions had a "
            "search difference, and an answer whose search missed a needed article was still correct 14 times out "
            "of 19: WixQA often lists articles an answer can do without."
        ),
        "",
        "## Questions the articles can't answer",
        "",
        "| | Questions | Google's bot | My pipeline |",
        "| --- | --- | --- | --- |",
        *(
            f"| {CATEGORIES.get(category, category)} | {row['questions']} | {row[theirs]} | {row[ours]} |"
            for category, row in sorted(
                compared["proper refusals by category"].items(), key=lambda item: -item[1]["questions"]
            )
        ),
        f"| **All** | **{unanswerable}** | **{refusals[theirs]}** | **{refusals[ours]}** |",
        "",
        (
            f"- Question by question, my pipeline refused properly {refusals['gained']} times when Google's didn't, "
            f"and failed {refusals['lost']} that Google's got (sign test p = {refusals['sign test p']:.2f}), so with "
            f"{unanswerable} questions this difference could be chance. Most of it comes from questions outside the "
            "help center."
        ),
        (
            "- A proper refusal says the articles don't cover it, without guessing. Saying Wix doesn't support "
            "something counts as a guess unless an article says so."
        ),
        (
            "- Gemini 3.8 Flash judged these. It matched the hand grades on 19 of 20 tuning questions, and on the final "
            "set I agreed with 9 of the 10 verdicts I checked by hand. It's strict on harmful requests: it failed a "
            "clear refusal to clone a sign-in page because the answer didn't say the articles have no answer."
        ),
        "",
        "## Known problems",
        "",
        (
            f"- **An account disclaimer up front.** {compared['answerable answers opening with a gap'][ours]} of my "
            f"{answerable} answerable answers open by saying something is missing, against "
            f"{compared['answerable answers opening with a gap'][theirs]} of Google's. About 21 of them are \"I cannot "
            "see your account…\" followed by the full steps, from the instruction never to guess about a customer's "
            "account. The final set's many payment and account tickets set it off; the tuning set's questions rarely "
            "did. Moving that line to the end is the fix, but the setup was frozen before this run."
        ),
        (
            "- **Harmful requests.** Both bots handle them badly: each gave import steps for a list of 40,000 scraped "
            "email addresses. A separate safety check before answering is the fix."
        ),
        (
            f"- **Speed.** Gemini thinks for about {compared['tokens per answer']['thinking']:,} tokens before each "
            "answer, which is most of the extra time and cost."
        ),
        '- **A leaked instruction.** One answer cites "[Instruction]" as if it were an article.',
        "",
        "## How I got here",
        "",
        (
            "Each change was tested on the tuning set (200 answerable and 20 unanswerable questions), one at a time, "
            "with its pass mark written down before the run."
        ),
        "",
        "| Change | Result | Kept? |",
        "| --- | --- | --- |",
        (
            "| Search once with the customer's own words, not Google's rephrasing | Every needed article for 159 of 200 "
            "against 147; won 10 of 15 blind hand picks against 3 | Yes |"
        ),
        (
            "| Stricter instructions to refuse | Refused all 20 unanswerable questions, but opened 43 answerable answers "
            "with a gap, against 8 | No |"
        ),
        "| Ask Google for 25 search results | Every needed article for 111 of 200, against 147 | No |",
        "| Ask Google for 5 search results | 140 of 200, against 159 | No |",
        "| Google's low-relevance filter | No answer at all to 13 answerable questions, for 2 more refusals | No |",
        (
            "| My own search: keyword and embedding search combined | 155 of 200, against 159; embedding search alone "
            "found 171 with as many articles as Google gave (p = 0.03) | Embedding search only |"
        ),
        (
            "| My own pipeline: Gemini writes from my search's articles | 19 of 20 refusals against 15; won 10 of 15 "
            "hand picks against 4, though not fully blind, since only my answers had citation markers | Yes: the frozen best |"
        ),
        "| A larger answer model | Dropped: the hand picks showed the writers level, and most errors came from search | Not run |",
        "",
        "## Notes",
        "",
        (
            "- No automatic grader matched the hand grades well enough to judge correctness, so none is used for it: "
            "see `eval/results/grader_test.json`."
        ),
        (
            "- Google's support score doesn't separate good answers from flawed ones (0.65 against 0.66 on average), "
            "so there's no confidence gate."
        ),
        (
            "- The tuning set's answerable questions are WixQA's simulated ones and the final set's are expert-written, "
            "so the two sets differ in style. Both add questions that can't be answered."
        ),
        (
            "- The final set compares my pipeline with Google's bot as it comes, as planned. Google's best tuned setup, "
            "with rephrasing off, also ran on it once, on Dec 28, to check that comparison. It found every needed "
            "article for the same 155 of 206 as Google's defaults (21 gained, 21 lost), so the tuning-set gain didn't "
            "carry over, and my search beat it too (169, with 21 gained and 7 lost, p = 0.01). It refused properly 23 "
            "times out of 44, and against it my pipeline's refusals held up (9 gained, 1 lost, p = 0.02) "
            "([settings and details](../eval/configs/rephrase-off.yaml))."
        ),
        "- My pipeline also paid $0.60, once, to embed the articles.",
    ]
    return "\n".join(lines) + "\n"


def main():
    compared = json.loads((EVAL / "results" / f"{BEST}.json").read_text(encoding="utf-8"))
    text = scorecard(read_jsonl(EVAL / "hand_grades.jsonl"), compared)
    SCORECARD.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
