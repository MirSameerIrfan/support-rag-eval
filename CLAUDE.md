# support-rag-eval

Support bot over the 6,221 WixQA help articles, built on Google Agent Search (Discovery Engine), plus a Python eval harness and a public scorecard and chat demo.

The full plan, with a "done when" check for each step, is in `docs/plan.md` (local only, gitignored). Read the relevant phase before starting a step, and tick its box when the check passes.

## Commands

- `uv sync`: install dependencies
- `uv run pytest`: run tests
- `uv run ruff check .`: lint

## Rules

- **Document ID = WixQA article `id`.** Citations are scored by comparing IDs, so never let Agent Search generate them. They are 64-character hex strings; the API limit is 128.
- **Tune on the tuning set only.** The final test set (ExpertWritten + unanswerables) runs once, in Step 4.2. Don't use it to choose settings.
- **One change per experiment.** Every config differs from `baseline` in one setting, until `best`.
- **`answer.py` is the only Python caller of the Answer API.** It logs every call to `eval/runs/`.
- **API calls cost money.** Only Discovery Engine usage is covered by the credit, which expires Feb 27, 2027. Confirm with the user before indexing or any run over 20 questions. Runs must be resumable.
- **Auth is application default credentials.** No API keys in code. Pass the Google Cloud project explicitly rather than relying on the gcloud default.

## WixQA

Subsets: `wix_kb_corpus` (6,221), `wixqa_expertwritten` (200), `wixqa_simulated` (200), `wixqa_synthetic` (6,221). All use the `train` split.

Corpus columns: `id`, `url`, `title`, `contents` (plain text), `html_content`, `article_type`. Question columns: `question`, `answer`, `article_ids`.

Build the HTML files from `html_content`, not `contents`: it keeps the `h2`, list and table tags that the layout parser splits on. It almost always omits the title, so add `title` as an `h1`.
