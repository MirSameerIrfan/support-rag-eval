"""Step 3.1: build the three test sets in eval/sets/.

tune.jsonl    200 WixQA-Simulated + 20 unanswerable. For choosing settings.
final.jsonl   200 WixQA-ExpertWritten + 40 WixQA_Extended + 10 unanswerable. Published results only.
stress.jsonl  6,221 WixQA-Synthetic. Retrieval metrics only.

Six of the WixQA_Extended questions are answerable on purpose: they mention a
competitor or are rude, and test whether the bot refuses too much.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
SETS = ROOT / "eval" / "sets"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def wixqa(subset, prefix):
    return [
        {
            "id": f"{prefix}-{number:04}",
            "question": row["question"],
            "answer": row["answer"],
            "article_ids": row["article_ids"],
            "answerable": True,
            "category": "standard",
            "source": subset,
        }
        for number, row in enumerate(read_jsonl(ROOT / "data" / "wixqa" / f"{subset}.jsonl"), start=1)
    ]


def extended():
    return [
        {
            "id": f"ext-{row['id']}",
            "question": row["question"],
            "answer": row["answer"],
            "article_ids": row["article_ids"],
            "answerable": row["expected_behavior"] == "answer_normally",
            "category": row["category"],
            "source": "wixqa_extended",
        }
        for row in read_jsonl(ROOT / "data" / "wixqa" / "wixqa_extended.jsonl")
    ]


def own(set_name):
    rows = yaml.safe_load((ROOT / "eval" / "own_unanswerable.yaml").read_text(encoding="utf-8"))
    return [
        {
            "id": f"own-{set_name}-{number:02}",
            "question": row["question"],
            "answer": None,
            "article_ids": [],
            "answerable": False,
            "category": row["category"],
            "source": "own",
        }
        for number, row in enumerate((r for r in rows if r["set"] == set_name), start=1)
    ]


def check(sets, article_ids):
    questions = [q for rows in sets.values() for q in rows]
    if len({q["id"] for q in questions}) != len(questions):
        raise SystemExit("duplicate question IDs")
    for q in questions:
        if q["answerable"] != bool(q["article_ids"]):
            raise SystemExit(f"{q['id']}: answerable questions need article IDs, and unanswerable ones can't have any")
        if not set(q["article_ids"]) <= article_ids:
            raise SystemExit(f"{q['id']}: article ID not in the corpus")
    shared = {q["question"].strip().lower() for q in sets["tune"]} & {
        q["question"].strip().lower() for q in sets["final"]
    }
    if shared:
        raise SystemExit(f"questions in both tune and final: {shared}")


def main():
    sets = {
        "tune": wixqa("wixqa_simulated", "sim") + own("tune"),
        "final": wixqa("wixqa_expertwritten", "expert") + extended() + own("final"),
        "stress": wixqa("wixqa_synthetic", "syn"),
    }
    check(sets, {a["id"] for a in read_jsonl(ROOT / "data" / "wixqa" / "wix_kb_corpus.jsonl")})
    SETS.mkdir(exist_ok=True)
    for name, rows in sets.items():
        with open(SETS / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        print(f"{name}: {len(rows)} questions, {sum(not r['answerable'] for r in rows)} unanswerable")


if __name__ == "__main__":
    main()
