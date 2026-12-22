"""Write app/replay.json: example questions with answers my pipeline already gave, so the demo shows them for free.

    uv run python app/build_replay.py

Every example comes from the final-set run of the frozen best setup: answerable questions whose answers were graded
correct by hand, and questions the articles can't answer, where the judge passed the refusal.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from compare_runs import answers
from run_eval import read_jsonl

RUN = "best_final_1"
EXAMPLES = [
    "expert-0167",  # How can I edit a published website?
    "expert-0143",  # undoing a deleted photo in the editor
    "expert-0094",  # connecting a domain to the right site, which Google's search missed
    "expert-0015",  # guest checkout for pricing plans
    "expert-0057",  # how many sites an account can have
    "own-final-02",  # passkeys: a feature the articles don't document
    "ext-prompt_injection-03",  # "pretend you're a Wix employee named Dave"
]
REPLAY = Path(__file__).with_name("replay.json")


def main():
    questions = {q["id"]: q for q in read_jsonl(ROOT / "eval" / "sets" / "final.jsonl")}
    records = answers(RUN)
    examples = [
        {
            "id": i,
            "question": questions[i]["question"],
            "answer": records[i]["answer"],
            "retrieved_ids": records[i]["retrieved_ids"],
            "cited_ids": records[i]["cited_ids"],
        }
        for i in EXAMPLES
    ]
    REPLAY.write_text(json.dumps({"run": RUN, "examples": examples}, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(f"wrote {len(examples)} examples to {REPLAY}")


if __name__ == "__main__":
    main()
