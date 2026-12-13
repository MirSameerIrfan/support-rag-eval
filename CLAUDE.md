# support-rag-eval

Support bot over the 6,221 WixQA help articles, built on Google Agent Search (Discovery Engine), plus a Python eval harness and a public scorecard and chat demo.

The full plan, with a "done when" check for each step, is in `docs/plan.md` (local only, gitignored). Read the relevant phase before starting a step, and tick its box when the check passes.

## Commands

- `uv sync`: install dependencies
- `uv run pytest`: run tests
- `uv run ruff check .`: lint
- `uv run python ingest/download.py`: download WixQA to `data/wixqa/`
- `uv run python ingest/build_kb.py`: build `data/html/` and `data/metadata.jsonl` (the bucket name is written into the metadata, so rerun with `--bucket` if it changes)
- `uv run python ingest/create_store.py <store> --chunk-size 500`: print the cost of a new data store; add `--run` to create it and import (costs money)
- `uv run python ingest/create_app.py <store>`: create the search app for a data store

## Rules

- **Document ID = WixQA article `id`.** Citations are scored by comparing IDs, so never let Agent Search generate them. They are 64-character hex strings; the API limit is 128.
- **Tune on the tuning set only.** Don't run anything on the final test set (`eval/sets/final.jsonl`) before Step 4.2, where baseline and best each run on it once.
- **One change per experiment.** Every config differs from `baseline` in one setting, until `best`.
- **`answer.py` is the only caller of the Answer API.** The eval harness and the demo backend (Python, FastAPI) both use it. It logs every call to `eval/runs/`.
- **API calls cost money.** Confirm with the user before indexing or any run over 20 questions. Runs must be resumable.
- **Auth is application default credentials.** No API keys in code. Pass the Google Cloud project explicitly rather than relying on the gcloud default.

## WixQA

Subsets: `wix_kb_corpus` (6,221), `wixqa_expertwritten` (200), `wixqa_simulated` (200), `wixqa_synthetic` (6,221). All use the `train` split.

Corpus columns: `id`, `url`, `title`, `contents` (plain text), `html_content`, `article_type`. Question columns: `question`, `answer`, `article_ids`.

The HTML files are built from `html_content`, not `contents`. Both hold the same text, but `contents` runs sentences together and has no tags for the layout parser to split on. `build_kb.py` adds the title as an `h1`, since `html_content` almost always omits it. 29 articles are a title with no body.

`clean_html.py` turns collapsible titles and tab names into headings. Without it the parser glues FAQ questions to their answers, and tabbed steps (such as Wix Editor and Studio Editor) lose which tab they belong to. Text must stay unchanged apart from where tab names sit.

## Test sets

`eval/build_sets.py` writes `tune.jsonl` (220), `final.jsonl` (250) and `stress.jsonl` (6,221) to `eval/sets/`. Use the `answerable` field to pick metrics: correctness, completeness and retrieval for answerable questions, abstention for the rest. Report retrieval both as any needed article found (hit@k) and as every needed article found (all@k), because hit@k hides half-answered multi-article questions. Report abstention by `category`, because refusing abuse or off-topic requests is easier than admitting the articles have no answer.

Six WixQA_Extended questions in the final set are answerable on purpose, so that set has 206 answerable and 44 unanswerable questions, not the 200 and 50 in the plan.

Our own 30 unanswerable questions are in `eval/own_unanswerable.yaml`. Before adding one, read the closest articles: a feature that is never named can still have an answer, such as Zapier for an unlisted app.
