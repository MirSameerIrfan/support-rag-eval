# support-rag-eval

Support bot over the 6,221 WixQA help articles, built on Google Agent Search (Discovery Engine), plus a Python eval harness and a public scorecard and chat demo.

The full plan, with a "done when" check for each step, is in `docs/plan.md` (local only, gitignored). Read the relevant phase before starting a step, and tick its box when the check passes.

## Commands

- `uv sync`: install dependencies
- `uv run pytest`: run tests
- `uv run ruff check .`: lint
- `uv run python ingest/download.py`: download WixQA to `data/wixqa/`
- `uv run python ingest/build_kb.py`: build `data/html/` and `data/metadata.jsonl` (the bucket name is written into the metadata, so rerun with `--bucket` if it changes)

## Rules

- **Document ID = WixQA article `id`.** Citations are scored by comparing IDs, so never let Agent Search generate them. They are 64-character hex strings; the API limit is 128.
- **Tune on the tuning set only.** The final test set (ExpertWritten + unanswerables) runs once, in Step 4.2. Don't use it to choose settings.
- **One change per experiment.** Every config differs from `baseline` in one setting, until `best`.
- **`answer.py` is the only Python caller of the Answer API.** It logs every call to `eval/runs/`.
- **API calls cost money.** Confirm with the user before indexing or any run over 20 questions. Runs must be resumable.
- **Auth is application default credentials.** No API keys in code. Pass the Google Cloud project explicitly rather than relying on the gcloud default.

## WixQA

Subsets: `wix_kb_corpus` (6,221), `wixqa_expertwritten` (200), `wixqa_simulated` (200), `wixqa_synthetic` (6,221). All use the `train` split.

Corpus columns: `id`, `url`, `title`, `contents` (plain text), `html_content`, `article_type`. Question columns: `question`, `answer`, `article_ids`.

The HTML files are built from `html_content`, not `contents`. Both hold the same text, but `contents` runs sentences together and has no tags for the layout parser to split on. `html_content` almost always omits the title, so `build_kb.py` adds it as an `h1`. 29 articles are a title with no body.
