# support-rag-eval

A support bot that answers from the Wix help center, and a Python harness that tests it on questions with known answers.

**Status:** the baseline is measured on the tuning set ([scorecard](docs/scorecard.md)). Experiments are under way: a stricter prompt stopped the bot guessing but made it too cautious, so it was [rejected](eval/configs/strict-prompt.yaml).

## Layout

| Folder | Contents |
| --- | --- |
| `data/` | Downloaded WixQA dataset (gitignored) |
| `ingest/` | Scripts to prepare and upload the articles |
| `eval/` | Harness, configs, test sets and results |
| `app/` | React chat demo and scorecard |
| `docs/` | Findings and failure write-ups |

## Setup

Needs [uv](https://docs.astral.sh/uv/) and the [gcloud CLI](https://cloud.google.com/sdk/docs/install).

```sh
uv sync
gcloud auth application-default login
```

## Prepare the articles

```sh
uv run python ingest/download.py   # WixQA into data/wixqa/
uv run python ingest/build_kb.py   # data/html/ and data/metadata.jsonl
```

After uploading `data/html/` to a Cloud Storage bucket, create a data store. This prints a cost estimate; add `--run` to create the store and import the articles.

```sh
uv run python ingest/create_store.py wix-kb-500 --chunk-size 500
```

Then create the search app that answers questions from it:

```sh
uv run python ingest/create_app.py wix-kb-500
```

## Ask a question

```sh
uv run python eval/answer.py "How do I connect a domain I already own?"
```

Settings are in `eval/configs/baseline.yaml`. Every call is logged to `eval/runs/`.

## Run an evaluation

This shows the size and cost of a run. Add `--run` to start it. A stopped run carries on where it left off.

```sh
uv run python eval/run_eval.py --config baseline --set tune
```

Scores are saved to `eval/results/`.

`eval/hand_grades.jsonl` holds 80 answers graded by hand. This checks how well the automatic graders agree with them:

```sh
uv run python eval/compare_graders.py
```

## Build the test sets

```sh
uv run python eval/build_sets.py   # tune, final and stress sets in eval/sets/
```

## Data

Articles and questions come from [WixQA](https://huggingface.co/datasets/Wix/WixQA) by Wix.com AI Research (MIT license). Some out-of-scope questions come from [WixQA_Extended](https://huggingface.co/datasets/jniechcial/WixQA_Extended) (MIT license). This project is not affiliated with Wix.
