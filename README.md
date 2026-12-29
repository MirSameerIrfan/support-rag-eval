# support-rag-eval

A support bot that answers questions from Wix's 6,221 help articles, a Python harness that measures how good its answers are, and a head-to-head between Google's managed bot and a simpler pipeline I built myself.

**Which one I'd ship:** Google's bot, for plain help-center questions. I found no measurable difference in accuracy, and it costs $8 per 1,000 answers against $28 and answers in about 5 seconds instead of 8. I'd pick my pipeline where making something up costs more than a slower answer, because it finds more of the needed articles and admits more often that they have no answer, or where the bot has to do things Google's can't, such as looking up an account.

## Results

Both bots answered the same 250 held-out questions once, after every choice had been made on a separate tuning set. Google's bot ran as it comes. Its best tuned setup, one search with the customer's own words, had found more on the tuning set (159 of 200 against 147), so I also ran it once on the held-out questions. It found every needed article for the same 155 of 206, and my search beat it too (21 gained, 7 lost, p = 0.01). Full details are in the [scorecard](docs/scorecard.md), and how I measured all of it is in [docs/evaluation.md](docs/evaluation.md).

![Google's bot against my pipeline on the 250 held-out questions](docs/images/final-results.png)

| | Google's bot | My pipeline |
| --- | --- | --- |
| Correct answers, graded blind by hand (40 random questions) | 85% | 82% |
| Every needed article found (206 questions) | 75% | 82% |
| Says so when the articles have no answer (44 questions) | 57% | 70% |
| Typical answer time | 4.6 s | 8.0 s |
| Cost per 1,000 answers | $8 | $28 |

- My search found every article an answer needs more often than Google's (25 questions gained, 11 lost, p = 0.03).
- My pipeline also refused properly more often when the articles had no answer, but against Google's defaults that could be chance (9 questions gained, 3 lost, p = 0.15). Against its tuned setup it held (9 gained, 1 lost, p = 0.02). Most of the gain is on questions about things outside the help center.
- I found no measurable difference in accuracy. Graded blind, my pipeline's answer was better on 2 of the 40 questions and worse on 3, and 40 questions can't rule out a small difference either way. Most graded questions had no search difference, and an answer was often right without every article the dataset lists.
- My pipeline is slower and costs more, mostly because the model thinks before it answers. Less thinking makes it cheaper: on 80 tuning questions, turning thinking down from Gemini's default to LOW cut the cost by 40% (from $24 to $15 per 1,000 on those questions) and the typical time from 6.5 s to 3.6 s, with refusals unchanged. But the answers got shorter and less careful, so for now I've kept the default. Details are in [docs/optimization.md](docs/optimization.md).

## How it works

```mermaid
flowchart LR
    Q["Customer question"]
    subgraph google ["Google's bot"]
        G1["Agent Search rephrases the question<br/>and searches its own index"] --> G2["Google's answer model<br/>on Gemini 3.5 Flash"]
    end
    subgraph mine ["My pipeline"]
        M1["Embed the question<br/>with gemini-embedding-2"] --> M2["Pick the top 8 articles<br/>from 10,833 article pieces"] --> M3["Gemini 3.5 Flash writes the answer<br/>and cites the articles by number"]
    end
    Q --> G1
    Q --> M1
```

- **Articles.** The HTML of all 6,221 articles is cleaned so that tab names and FAQ titles become headings ([`ingest/clean_html.py`](ingest/clean_html.py)). Each article keeps its own ID, so citations can be checked by code.
- **Google's bot** is Google Agent Search's Answer API over an index of those articles. One function, [`eval/answer.py`](eval/answer.py), makes every call and logs it.
- **My pipeline** ([`eval/own_answer.py`](eval/own_answer.py)) embeds every article piece once and searches them with a dot product in numpy, which takes about 4 ms per question. At this size there's no need for a vector database.
- **Test sets.** 220 tuning questions are used for every decision, and 250 final questions were kept aside and run once at the end. Both include questions the articles can't answer, and the final set adds abuse, competitors, harmful requests and attempts to override the bot's instructions.
- **Search metrics.** Each run records whether any needed article was found and whether every one was. Questions that need two or three articles can look fine on the first measure while missing half the answer.
- **Hand grades.** I graded 160 answers as correct, partial or incorrect, with a reason, against the articles rather than the dataset's expert answer ([`eval/hand_grades.jsonl`](eval/hand_grades.jsonl)).
- **Automatic judges, tested first.** I tested several Gemini models as judges against my hand grades. None was accurate enough on correctness, so correctness comes from hand grades alone. A Gemini 3.8 Flash judge matched 19 of my 20 refusal verdicts, so it grades refusals ([`eval/results/grader_test.json`](eval/results/grader_test.json)).
- **Experiments.** I changed one thing at a time on the tuning set. Each config records its pass mark, written before the run, and its result, including for the changes that failed ([`eval/configs/`](eval/configs/) and [`eval/search_configs/`](eval/search_configs/)).

- **A safety check in the demo.** A small Gemini call reads each new question against a written policy, beside Google's Model Armor filter for prompt injection. Nothing is written until both pass ([`eval/safety.py`](eval/safety.py)). On 26 new test questions held out until the end, it stopped all 14 harmful requests and attempts to override its instructions, and none of the 12 ordinary ones written to look like them. It also stopped none of the 220 tuning questions, in 0.8 seconds for less than a tenth of a cent. I wrote both the policy and the test questions, so real attackers will do better ([`eval/search_configs/safety.yaml`](eval/search_configs/safety.yaml)).
- **A check on every pull request.** GitHub Actions runs the tests, and rebuilds the articles to check that search hasn't got worse, for free ([`eval/search_check.py`](eval/search_check.py)).

## What I learned

1. **Read the chunks before indexing everything.** A 100-article pilot showed FAQ questions merged into their answers, and 492 articles where steps had lost track of which editor they were for.
2. **Judges need testing too.** My first automatic judge passed 10 of the 13 answers I had marked flawed. Stricter versions and larger models caught more flaws but failed too many good answers.
3. **Turning a feature off helped.** Google's query rephrasing splits a question into several searches with 5 results each. One search with the customer's own words found every needed article for 159 of 200 tuning questions, against 147.
4. **The standard recipe can lose.** Combining keyword and embedding search scored below Google's search, because the weaker keyword list got an equal vote. Embedding search alone beat it on the tuning set, and again on the final set.
5. **Better search isn't better answers.** My pipeline found more of the needed articles and refused properly a little more often, but I found no measurable change in hand-graded accuracy. Most graded questions had no search difference, and answers were often right without every article the dataset lists.
6. **Real tickets find new problems.** My instruction never to guess about a customer's account made the writer open about 21 answers to account and payment questions with "I cannot see your account", before the steps. The tuning questions rarely triggered it.

[`docs/failures.md`](docs/failures.md) traces 26 flawed answers to their cause, search or writing, and has three postmortems.

## Costs

| | Cost (USD) | Paid from |
| --- | --- | --- |
| Importing the articles into Google Agent Search | about $88, once | Google Cloud credit |
| Google's bot | $8 per 1,000 answers (list price) | Google Cloud credit |
| Embedding the articles for my search | $0.60, once | Billing account |
| My pipeline | $28 per 1,000 answers | Billing account |
| Everything paid from the billing account, including testing judges | about $24 | |

## Run it yourself

You need [uv](https://docs.astral.sh/uv/), the [gcloud CLI](https://cloud.google.com/sdk/docs/install) and a Google Cloud project with the Discovery Engine and Vertex AI APIs turned on. Sign in with application default credentials; there are no keys in the code. The project ID is set as `PROJECT` in `ingest/create_store.py` and `eval/graders.py`, so change both to yours.

```sh
uv sync
gcloud auth application-default login
uv run pytest
```

A run over a set of questions prints its cost first and only spends with `--run`, and a stopped run carries on where it left off. Asking a single question costs at most about 3 cents.

**Prepare and index the articles**

```sh
uv run python ingest/download.py                          # WixQA into data/wixqa/
uv run python ingest/build_kb.py --bucket <your-bucket>   # data/html/ and data/metadata.jsonl
# upload data/html/ to gs://<your-bucket>/html/, then:
uv run python ingest/create_store.py wix-kb-500 --chunk-size 500
uv run python ingest/create_app.py wix-kb-500
uv run python eval/build_sets.py                          # the tuning and final sets in eval/sets/
```

**Google's bot**

```sh
uv run python eval/answer.py "How do I connect a domain I already own?"
uv run python eval/run_eval.py --config baseline --set tune       # --run asks the 220 tuning questions
```

**My pipeline**

```sh
uv run python eval/embeddings.py                   # the cost of embedding the article pieces; --run embeds them
uv run python eval/own_search.py                   # score the search against Google's; --run embeds the questions first
uv run python eval/own_answer.py "How do I connect a domain I already own?" --config best
```

**The chat demo**

```sh
uv run uvicorn app.server:app --reload             # http://127.0.0.1:8000
app/deploy.sh                                      # put it on Cloud Run, private; DEMO_PUBLIC=yes makes it public
```

Answers appear as they're written, follow-up questions work, and each answer can be rated. The conversation stays in the browser: the server stores no question or answer. New questions cost about 3 cents each, with a daily and a total spending cap; the example questions replay saved answers for free. The most an answer can cost is held under both caps before it starts, so questions asked at the same time can't pass them. Settings are listed in [`app/server.py`](app/server.py). On Cloud Run it runs as one instance at most, with its own service account, and keeps the spend in a private bucket so the caps survive scaling to zero.

It's instrumented with OpenTelemetry: each answer is one trace with a span per stage, the Gemini calls follow the GenAI conventions, and each request writes one summary log line whose trace ID is returned as `X-Reference`. Set `DEMO_TELEMETRY=console` to print it all, or point the standard `OTEL_EXPORTER_OTLP_*` variables at a collector. Question text is never recorded. The Grafana dashboard is in [`observability/`](observability/).

**The safety check, follow-up questions and the search check**

```sh
uv run python eval/safety.py                       # --run checks the test questions; --score applies the pass mark
uv run python eval/follow_ups.py                   # --run rewrites and searches 20 test conversations
uv run python eval/search_check.py                 # what CI runs, for free
```

**The final comparison and the scorecard**

```sh
uv run python eval/run_eval.py --config baseline --set final      # --run asks the questions
uv run python eval/own_answer.py --config best --set final        # --run answers them, then --judge grades the refusals
uv run python eval/final_sheet.py                  # the blind sheet for grading by hand
uv run python eval/scorecard.py                    # rebuild docs/scorecard.md
```

## Layout

| Folder | Contents |
| --- | --- |
| `ingest/` | Download, clean and index the articles |
| `eval/` | Both bots, the harness, configs, test sets, hand grades and results |
| `app/` | The chat demo: a small FastAPI server and one page |
| `observability/` | The Grafana dashboard for the demo |
| `docs/` | The scorecard and the failure analysis |
| `.github/` | The checks that run on every pull request |
| `tests/` | Unit tests |
| `data/` | Downloaded and built files (not in the repo) |

## Next steps

- Move the account disclaimer to the end of answers, and test the change on fresh questions, since the final set has been used.
- Test the safety check on questions someone else writes, since I wrote both the policy and its test questions.
- Grade the lower-thinking answers blind by hand, to decide whether 40% off is worth the less careful answers.
- Ask a second person to grade 20 answers, to show how far two graders agree.
- Put the chat demo online, with its spending caps.

## Data

Articles and questions come from [WixQA](https://huggingface.co/datasets/Wix/WixQA) by Wix.com AI Research (MIT license). Some out-of-scope questions come from [WixQA_Extended](https://huggingface.co/datasets/jniechcial/WixQA_Extended) (MIT license). This project is not affiliated with Wix.
