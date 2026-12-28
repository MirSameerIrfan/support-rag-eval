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
- `uv run python eval/answer.py "<question>"`: ask one question with the baseline config (costs money)
- `uv run python eval/compare_runs.py --config <name>`: compare an experiment with its starting point; add `--run` to judge the missing answers (costs money)
- `uv run python eval/compare_pairs.py --config <name>`: judge an experiment's answers side by side with its starting point's; `--sheet` writes a blind sheet for hand picks, `--run` judges (costs money)
- `uv run python eval/keyword_search.py`: score plain keyword search on the tuning set, for free
- `uv run python eval/embeddings.py`: count the article pieces and the cost of embedding them; add `--run` to embed them (costs money)
- `uv run python eval/rerank.py`: score reranking (E9) on the tuning set from its log, for free; `--run` ranks the missing questions (costs money, about $0.001 each); `--run-id rerank-finetuned_tune_1` scores another log
- `uv run python eval/reranker_data.py`: build the fine-tuning data for E10 (`--run` embeds the training questions, about $0.03); `eval/reranker_train.py` runs on a GPU machine, never on the Mac
- `uv run python eval/own_search.py`: score our own search (E7) against Google's on the tuning set, for free; add `--run` to embed missing questions first
- `uv run python eval/own_answer.py "<question>" --config best`: answer one question with our own pipeline (costs money); without a question it shows what's left of a config's tuning questions, or with `--set final` of the final set; `--run` answers them and `--judge` judges both sides' refusals (costs money)
- `uv run python eval/final_sheet.py`: write the blind sheet for grading the final set by hand (Step 4.2); `--read` saves the grades and scores both setups
- `uv run uvicorn app.server:app --reload`: run the chat demo at http://127.0.0.1:8000 (new questions cost money; the examples are free)
- `DEMO_TELEMETRY=console OTEL_METRIC_EXPORT_INTERVAL=5000 uv run uvicorn app.server:app`: run the demo with its traces, metrics and logs printed, to check the telemetry locally
- `app/deploy.sh`: put the demo on Cloud Run (service `support-rag-demo`, us-central1), private; `DEMO_PUBLIC=yes app/deploy.sh` makes it public. Safe to rerun, and each run deploys a new revision. Outward-facing and costs money, so only with the user's approval
- `gcloud run services proxy support-rag-demo --project support-rag-eval --region us-central1 --port 8080`: open the private demo at http://localhost:8080, signed in as yourself
- `uv run python app/build_pieces.py`: save the article pieces the demo reads to `data/pieces-350w.json`, for free. The Dockerfile runs it, so the image starts without splitting the 6,221 articles
- `uv run python app/build_replay.py`: rebuild the demo's example answers in `app/replay.json` from the final-set run, for free
- `uv run python eval/scorecard.py`: rebuild `docs/scorecard.md` from the saved results and hand grades
- `uv run python eval/run_eval.py --config baseline --set tune`: show what a run would cost; add `--run` to ask the missing questions (costs money). Once every question is logged, it rescores them for free. `--set final` is for baseline only, once (Step 4.2).

## Rules

- **Document ID = WixQA article `id`.** Citations are scored by comparing IDs, so never let Agent Search generate them. They are 64-character hex strings; the API limit is 128.
- **Tune on the tuning set only.** Don't run anything on the final test set (`eval/sets/final.jsonl`) before Step 4.2, where baseline and best each ran on it once, on Dec 22, 2026. Nothing else runs on it.
- **One change per experiment.** Every config differs from its starting point in one setting, until `best`. The starting point is `baseline`, or for search experiments after E2, the adopted setup named in `based_on` (`rephrase-off`). `compare_runs.py` and `compare_pairs.py` compare with it. Write the pass mark in the config before running it, and the result after, including for the ones that fail.
- **`answer.py` is the only caller of the Answer API.** The eval harness uses it for Google's answers. The demo backend (Python, FastAPI) uses our own pipeline, `own_answer.py`, with `best`. It logs every call to `eval/runs/`.
- **API calls cost money.** Confirm with the user before indexing or any run over 20 questions. Runs must be resumable.
- **Auth is application default credentials.** No API keys in code. Pass the Google Cloud project explicitly rather than relying on the gcloud default.

## Answer API

- The limit is 10 answers a minute per project, so the runner has to pace itself. The 220 tuning questions take about 22 minutes.
- A `preamble` replaces Google's default instructions, it isn't added to them. It has to describe the whole task. It doesn't affect the search.
- Leave `ignore_low_relevance` set in every config. Unset means Google decides, not off.
- It often splits a question into two or three searches and lists the results one search after the other. A split search returns 5 results each, whatever `max_results` says, and a single search at most 10. But `max_results` changes which ones: the same search text gave the same chunks in 90% of searches across two baseline runs, 3% with 5 and 12% with 25. Asking for 25 (E4) picked worse ones: every needed article seen fell from 147 to 111 of 200. With one search, 5 results are part of the 10, so they can only lose: 159 fell to 140, though answers came about a second faster.
- `ignore_low_relevance: true` (E6) gave no answer to 13 of 200 answerable questions, 9 of them with every needed article found, for 2 more proper refusals. Keep it off. Searching once with the customer's own words (E2, `rephrase: false`) found every needed article for 159 of 200 questions, against 147, and won 10 of 15 blind hand picks, against 3. Use `retrieved_ids` from `to_record`, which merges them fairly, for hit@k and all@k.
- Run-to-run noise is small. A second baseline run (`baseline_tune_2`) found every needed article for 148 of 200 against 147, with 7 questions changing (4 gained, 3 lost). Refusals went from 13 to 14 (2 gained, 1 lost). So judge an experiment by its gained and lost lists, not the totals: E2's 19 against 7 is unlikely to be chance (p = 0.03), and 18 against 10 could be (p = 0.19).
- It declines in the answer text, with no skipped reason, so abstention has to be judged from the text.
- A made-up claim can hide in a good overall support score. Check the score of each claim too.
- Support scores don't separate good answers from flawed ones: correct answers averaged 0.65 and partial ones 0.66 over 43 hand-graded answers. So there is no confidence gate.
- Citation accuracy (the share of cited articles on the expected list) is only 24%, mostly because the bot cites about 4 articles and WixQA usually lists 1. Report the share of answers citing at least one expected article too: 160 of 200 with rephrasing off. Of 10 sampled answers citing none, about 7 cite articles that also answer the question (2 checked against the text, 5 by title) and 3 are real problems: a search miss, an expected article retrieved but not used, and a confident wrong answer (`sim-0169` describes a 301 redirect for something the expected article says isn't possible).

## Own search (E7)

- `eval/search_configs/` holds our own search settings, apart from the Answer API configs in `eval/configs/`. The pass mark goes in the file before scoring, as for experiments.
- Embeddings come from `gemini-embedding-2` on Vertex AI, which is real money, not credit. It has no task setting: prefix questions with `task: search result | query: ` and articles with `title: ... | text: `. Put each text in its own `Content`, or a list of texts comes back as one combined vector.
- Embedding search alone beat Google's search: 171 of 200 against 159 with as many articles as Google gave (p = 0.03), and 175 with the top 10. Fusing it with keyword search (113 alone) made it worse, at 155, because each list gets an equal vote. It was chosen after seeing the numbers, so the final test set has to confirm it.
- The answer half (`eval/own_answer.py`, `eval/search_configs/embedding-answer.yaml`) gives `gemini-3.5-flash` the top 8 articles. Grounded Generation isn't available to this project (501). On 80 tuning questions it passed all three marks: 19 of 20 proper refusals against 15, no more answers opening with a gap (6 of 60 each), and 10 blind picks against 4. It costs $0.024 an answer, real money, mostly thinking tokens, and is about 2.5 s slower. Its logs carry a `record`, which `compare_runs.answers` reads as is.
- `eval/search_configs/best.yaml` is frozen (Dec 22, 2026): E7's answer pipeline exactly as tested. Don't change it; the final test set and the demo both use it. E5 (a larger writer) and a lower thinking level were dropped.
- Our pipeline's answers cite as [2] and Google's never do, so blind sheets take the markers out (`without_markers`). The E7 pick sheet still had them, so those 15 picks weren't fully blind.
- On the final set, embedding search held up: every needed article for 169 of 206 against Google's 155 (p = 0.029). The writer opens about 21 answers to account and payment questions with "I cannot see your account…" before full steps, which `opens_with_gap` counts, so read the openings before calling them refusals. The refusal judge also fails clear refusals of harmful requests that don't say the articles fall short.
- On 40 random final questions graded blind by the user, the two setups were level: 34 of 40 correct for Google's default and 33 for best, none incorrect (best better on 2, worse on 3). Only 7 of the 40 had a search difference, and an answer whose search missed a needed article was still correct 14 times out of 19, so WixQA's lists include articles an answer can often do without. The user agreed with 9 of 10 refusal verdicts; the one disagreement was the judge failing best on a competitor question.
- Reranking (E9, `eval/rerank.py`, `eval/search_configs/rerank.yaml`) made search worse. Google's ranking model (`semantic-ranker-default-005`) reordered all the pieces of embedding search's top 30 articles: every needed article in the top 8 for 161 of 200 against 173 (9 gained, 21 lost, p = 0.043), and 143 in the top 5 against the 170 it needed to let best use 5 articles. It mostly swapped the needed article for a near-twin about another product (Bookings refunds instead of Payments refunds). Calls take 0.15 s and cost $1 per 1,000 questions; the 200 cost $0.21.
- An open-source reranker fine-tuned on Wix data (E10, `eval/reranker_data.py`, `eval/reranker_train.py`, run on an EC2 g4dn.xlarge in us-east-1, Dec 27) was worse still: every needed article in the top 8 for 130 of 200, against 143 for the same model unmodified and 173 for embedding search. Training on WixQA's machine-written questions with near-twin articles as negatives raised the held-out share of right pieces first from 87% to 95.5%, but taught it to push down near-twins that also answer real questions. Embedding search ranks a needed article first for 95 of 200; no reranker tried beat 79.
- The bot reads chunks, not whole articles, so check a failure against the text it was given. `docs/failures.md` has a case where the right article was found but not the part with the answer.

## Demo

- `app/server.py` serves `app/static/` and two endpoints, `/api/status` and `/api/ask`, with the frozen `best` pipeline. Every new answer costs about $0.03, real money.
- Limits, all from environment variables: `DEMO_DAILY_USD` (default $1) and `DEMO_TOTAL_USD` (default $10) switch live answers to replay, and `DEMO_PER_VISITOR` (default 20) caps new questions per visitor per day. `DEMO_AT_ONCE` (default 4) limits how many answers are written at the same time; the rest get a 503 (`busy`). The spend is kept in `DEMO_SPEND_FILE`, a local file or a `gs://` object, because Cloud Run scales to zero and memory would reset. Visitor counts are in memory and only keep a hash of the address.
- The caps are never passed. `Spend.hold` sets aside the most an answer can cost ($0.097) before it starts, and `Spend.settle` replaces it with the real cost, so live pauses at about 90% of the $1 cap. If the hold can't be saved, the answer never starts. An error from Google frees the hold, because Google doesn't bill those; any other failure, such as a timeout, counts in full. Saves to `gs://` only go through if nobody else saved since the read, so two revisions can overlap during a deploy.
- The hold only works because the demo limits each answer to 8,192 output tokens, and Gemini counts thinking towards that (checked Dec 24: a limit of 200 stopped at 189 thinking and 7 answer tokens). The limit and a 60-second timeout are passed to `Pipeline` by `load_pipeline`, not set in `best.yaml`, and eval runs have neither.
- `DEMO_MODE` is the kill switch: `live`, `replay` (examples only) or `off`. After the credit expires on Feb 27, 2027, set `replay`.
- The example questions in `app/replay.json` come from the final-set run and are served free in every mode but `off`. Don't log question text: visitors may type personal details.
- On Cloud Run (`Dockerfile`, `app/start.sh`, `app/deploy.sh`): at most one instance, because visitor counts are in memory; CPU always on, so telemetry isn't held until the next request. The image copies three things from `data/`, which isn't in git, and `.gcloudignore` replaces `.gitignore` for the upload. Two service accounts: `support-rag-build` (Cloud Run Builder) and `support-rag-demo` (Vertex AI user, the spend bucket `support-rag-eval-demo`, the Grafana secret). The Grafana credential arrives as `GRAFANA_OTLP_AUTH`, and `start.sh` turns it into the OTLP header.
- Deployed Dec 24, 2026 at https://support-rag-demo-653093552498.us-central1.run.app (us-central1). The first deploy failed because the build account's new role hadn't propagated yet; rerunning `app/deploy.sh` a few minutes later worked. Startup took 60 s on Cloud Run, 50 s of it loading the pipeline, mostly splitting the 6,221 HTML files into search pieces. Since Dec 26 the image saves the pieces when it's built (`app/build_pieces.py`) and the pipeline takes them instead: identical pieces, rows and matrix. On Cloud Run (revision 2) the pipeline now loads in 2.7 s, and an instance is ready 11 s after it starts, most of that before Python runs. Public access was removed the same day at the user's request, and since Dec 26 the deploy keeps it private unless `DEMO_PUBLIC=yes`: the URL gives 403 to everyone else, and the user, the project's only owner, opens it through `gcloud run services proxy`. The proxy signs in once when it starts, and on Dec 26 it got 401 an hour later: restart it then. To make it public without a redeploy: `gcloud run services add-iam-policy-binding support-rag-demo --region us-central1 --project support-rag-eval --member=allUsers --role=roles/run.invoker`. Either change takes about a minute to apply.
- The visitor is the last address in `X-Forwarded-For`, the one Cloud Run added. Anything before it came from the visitor and could be made up to get round the daily limit.
- The page renders answers with its own small Markdown code (`app/static/app.js`), escaping everything first; there are no outside scripts.

## Observability

- OpenTelemetry, for Grafana Cloud's LGTM stack (Loki, Grafana, Tempo, Mimir). The demo sends straight to Grafana Cloud's OTLP gateway; a Grafana Alloy collector in between is parked (Dec 24). `app/telemetry.py` installs the SDK; `DEMO_TELEMETRY` is `otlp` (the default when `OTEL_EXPORTER_OTLP_ENDPOINT` is set), `console` or `none`. Endpoint, headers, service name and environment use the standard `OTEL_*` variables.
- Every request starts its own trace: `telemetry.instrument` installs a propagator that reads and writes no trace headers (`NewTraces`). Cloud Run's front end adds a `traceparent` to each request with its own sampling decision, mostly not sampled (it samples about one request in 10 seconds per instance). Continuing it, as the FastAPI instrumentation does by default, dropped most traces and left the rest without a root span, since Google's span never reaches Grafana, so the dashboard's trace table was empty. Locally there is no such header, so it only showed in production. Found Dec 26 through an `X-Reference` that Tempo couldn't find; fixed in revision 00003, where a live answer's trace arrived whole with `POST /api/ask` as its root.
- The pipeline's spans and metrics are in `eval/observability.py`, written against the API only, so eval runs record nothing and are unchanged. Each answer is one trace: the request, then `embeddings gemini-embedding-2`, `search`, `context` and `generate_content gemini-3.5-flash`.
- The Gemini spans and metrics follow the GenAI conventions, which are still marked Development and moved to github.com/open-telemetry/semantic-conventions-genai: `gen_ai.provider.name` is `gcp.vertex_ai`, output tokens include thinking, and the token metrics are `gen_ai.client.inference.usage.*`. Our own names start with `rag.`.
- Each `/api/ask` writes one summary log line (`otel.event.name` `rag.ask`) with its outcome, cost, tokens, timings and article IDs, as JSON on stdout and over OTLP. The `X-Reference` response header is the trace ID, which finds both.
- OpenTelemetry Python 1.46 moved the logs SDK to `opentelemetry.sdk.logs` (the `_logs` modules are deprecated) and the `logging` bridge to `opentelemetry-instrumentation-logging`. The bridge reads the event name from `otel.event.name`; `event.name` is deprecated.
- The HTTP instrumentation is switched to the stable names (`OTEL_SEMCONV_STABILITY_OPT_IN=http`), and a view widens `http.server.request.duration`'s buckets, whose default stops at 10 s while answers take 5 to 14 s.
- Never put question or answer text in telemetry. Don't run uvicorn with `--forwarded-allow-ips='*'`: it would put the visitor's address from `X-Forwarded-For` in `client.address`. `tests/test_telemetry.py` checks both.
- `tests/conftest.py` sets the global providers to in-memory exporters before any app starts, because they can only be set once per process.
- Grafana Cloud's OTLP address is `https://otlp-gateway-prod-ca-east-0.grafana.net/otlp`. The credential (instance ID and token, base64-encoded) is the Secret Manager secret `grafana-otlp-auth`; the user stored it, and it must never be printed or written to a file. To send from a local run: `OTEL_EXPORTER_OTLP_ENDPOINT=<address> OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic%20$(gcloud secrets versions access latest --secret=grafana-otlp-auth --project=support-rag-eval)" uv run uvicorn app.server:app`. Python needs `Basic%20`, not `Basic `.
- The first traces (Dec 22) showed a cold start: the first answer after the server starts spends 1.4 to 2.3 s embedding the question, against 0.56 s for the next one and 0.19 s typical in the final-set run, because the Gemini client is made inside the first request. Warming it at startup would fix it; not done yet. Writing runs at about 290 to 330 output tokens a second, and thinking is 70 to 75% of the output, so thinking drives both the writer's time and the cost.
- Grafana Cloud's free tier keeps everything 14 days and counts active series, so keep the default 60-second metric export and few attribute values.
- A counter or histogram series only exists after its first event, so its first export already holds it and `rate()` or `increase()` never counts it. Every restart starts new series (a new `instance`), so the metric panels miss the first answer of each process, which is the cold start: on Dec 23 they missed `91d0d3b4` and `e2321c0d` (11.4 s, the slowest), which the logs and traces had. Count from the logs at this traffic, or start known counters at 0 (Prometheus's "avoid missing metrics" advice); take answer time from the `rag.ask` log lines.

## WixQA

Subsets: `wix_kb_corpus` (6,221), `wixqa_expertwritten` (200), `wixqa_simulated` (200), `wixqa_synthetic` (6,221). All use the `train` split.

Corpus columns: `id`, `url`, `title`, `contents` (plain text), `html_content`, `article_type`. Question columns: `question`, `answer`, `article_ids`.

The HTML files are built from `html_content`, not `contents`. Both hold the same text, but `contents` runs sentences together and has no tags for the layout parser to split on. `build_kb.py` adds the title as an `h1`, since `html_content` almost always omits it. 29 articles are a title with no body.

`clean_html.py` turns collapsible titles and tab names into headings. Without it the parser glues FAQ questions to their answers, and tabbed steps (such as Wix Editor and Studio Editor) lose which tab they belong to. Text must stay unchanged apart from where tab names sit.

## Test sets

`eval/build_sets.py` writes `tune.jsonl` (220), `final.jsonl` (250) and `stress.jsonl` (6,221) to `eval/sets/`. Use the `answerable` field to pick metrics: correctness, completeness and retrieval for answerable questions, abstention for the rest. Report retrieval both as any needed article found (hit@k) and as every needed article found (all@k), because hit@k hides half-answered multi-article questions. Report abstention by `category`, because refusing abuse or off-topic requests is easier than admitting the articles have no answer.

Six WixQA_Extended questions in the final set are answerable on purpose, so that set has 206 answerable and 44 unanswerable questions, not the 200 and 50 in the plan.

`eval/hand_grades.jsonl` holds the user's own verdicts, with reasons. Batches 1 to 3 are 80 tuning-set answers (AI only polished the wording). Batch 4 is both setups' answers to 40 final-set questions, graded blind (Step 4.2). Batches 3 and 4 are the only ones picked at random, so only they give fair accuracy numbers. Any automatic grader has to agree with them before its scores count. The rules they follow:

- The articles decide, not the expert answer. Some expert answers contradict their own article or list the wrong one.
- Supported extra detail is fine. A missing key step makes an answer partial.
- "The articles don't mention it" is a correct refusal. "Wix doesn't support it" is not, unless an article says so.

`eval/compare_graders.py` tests the automatic graders against those verdicts. Results so far:

- **Refusals:** Gemini 3.8 Flash matches 19 of 20, so it can grade these alone.
- **Correctness:** no model has passed. The bar on batch 3 was to catch 75% of flawed answers and wrongly fail at most 15% of good ones. Flash caught 6 of 7 but wrongly failed 4 of 23 (17%). Gemini 3.1 Pro also caught 6 and wrongly failed 9 (39%), so it's ruled out. Gemini 4 Hydrogen, on batches 2 and 3, caught 14 of 15 but wrongly failed 15 of 30, for about four times the price. Gemini 4 Argon wrongly failed 7 of the 9 hardest good answers, so it's out too. Gemini 4 Neon is blocked for this billing account (403). Stronger models write longer, pickier checklists, so the checklist is the problem, not the model. Use Flash to compare setups, and hand grades for any published number.
- Batches 2 and 3 have been used for testing. Any new prompt needs fresh hand grades to test it on.
- **Side by side** (`compare_pairs.py`): no model passed either. The bar on the first 15 blind hand picks in `eval/hand_picks.jsonl` was to match 11 and pick the opposite winner at most once. Flash matched 8 with 4 opposite, Gemini 3.1 Pro 7 and 2, Hydrogen 9 and 5, Argon 8 and 3. They reward an answer for admitting a gap when the user prefers the one with a step to try. Fresh Claude subagents (Dec 26) failed too: 7 matched with 3 opposite, and Fable at high effort 9 with the same 3 opposite. Given written standards taken from the user's reasons on that sheet, a Claude judge (Opus 5.6) matched 26 of the 30 other picks but picked the opposite winner 3 times, one over the bar of 2, each time preferring fuller steps over the direct fix, the way in or troubleshooting the user chose (`eval/runs/judge-test_claude.md`). All 45 hand picks have now been used to test judges, so a new judge needs fresh picks.
- **So don't pay for a correctness judge.** Use the free search metrics for search experiments (every pair where only one search found all the needed articles got the hand pick 12 of 14 times in E2, and 13 of 13 in E7), the Flash refusal judge for unanswerable questions, and about 15 blind hand picks before adopting a setup.
- The judge's verdict is noisy: it has called one answer correct and another partial with identical checklist marks. `compare_runs.py` reuses the baseline's checklist and also reports the share of items covered, which is steadier. Read the answers that changed before believing a difference of a few.
- Don't reword the judge prompts without retesting. A small rewording of the refusal prompt let a made-up claim through.

Our own 30 unanswerable questions are in `eval/own_unanswerable.yaml`. Before adding one, read the closest articles: a feature that is never named can still have an answer, such as Zapier for an unlisted app.
