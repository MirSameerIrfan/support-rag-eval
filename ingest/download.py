"""Step 1.1: download the four WixQA subsets, plus WixQA_Extended, to data/wixqa/ as JSONL."""

from pathlib import Path

from datasets import concatenate_datasets, load_dataset

REPO = "Wix/WixQA"
REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"  # pinned so results are reproducible
EXTENDED_REPO = "jniechcial/WixQA_Extended"
EXTENDED_REVISION = "06142982e61c8da8976c4ab56b310198b7a723a7"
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

    splits = load_dataset(EXTENDED_REPO, revision=EXTENDED_REVISION)
    extended = concatenate_datasets([splits["train"], splits["validation"]])
    if len(extended) != 40:
        raise SystemExit(f"wixqa_extended: expected 40 rows, got {len(extended)}")
    extended.to_json(OUT / "wixqa_extended.jsonl", force_ascii=False)
    print(f"wixqa_extended: {len(extended)} rows")


if __name__ == "__main__":
    main()
