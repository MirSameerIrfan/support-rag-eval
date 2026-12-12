"""Step 1.1: download the four WixQA subsets to data/wixqa/ as JSONL."""

from pathlib import Path

from datasets import load_dataset

REPO = "Wix/WixQA"
REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"  # pinned so results are reproducible
OUT = Path(__file__).parents[1] / "data" / "wixqa"

EXPECTED_ROWS = {
    "wix_kb_corpus": 6221,
    "wixqa_expertwritten": 200,
    "wixqa_simulated": 200,
    "wixqa_synthetic": 6221,
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for subset, expected in EXPECTED_ROWS.items():
        rows = load_dataset(REPO, subset, split="train", revision=REVISION)
        if len(rows) != expected:
            raise SystemExit(f"{subset}: expected {expected} rows, got {len(rows)}")
        rows.to_json(OUT / f"{subset}.jsonl", force_ascii=False)
        print(f"{subset}: {len(rows)} rows")


if __name__ == "__main__":
    main()
