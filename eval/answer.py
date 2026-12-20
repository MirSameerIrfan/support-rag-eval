"""Steps 2.1 and 2.3: ask the bot a question. Nothing else calls the Answer API.

    uv run python eval/answer.py "How do I connect a domain I already own?"

Every call is logged to eval/runs/, so a wrong answer can be looked up later.
"""

import argparse
import functools
import json
import time
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path

import yaml
from google.api_core.exceptions import GoogleAPIError
from google.cloud import discoveryengine_v1 as de

EVAL = Path(__file__).parent
RUNS = EVAL / "runs"
ENGINES = "projects/support-rag-eval/locations/global/collections/default_collection/engines"
TIMEOUT_SECONDS = 120


def read_config(name):
    return yaml.safe_load((EVAL / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def load_config(name):
    """The settings sent to the API. `based_on` only says what an experiment is compared with, so it is left out."""
    return {key: value for key, value in read_config(name).items() if key != "based_on"}


def starting_point(name):
    """The config an experiment changes one setting of: the adopted setup it names in `based_on`, or the baseline."""
    return read_config(name).get("based_on", "baseline")


def build_request(question, *, app, model, max_results, rephrase, ignore_low_relevance, preamble):
    """Takes every setting by name with no defaults, so a missing or misspelled one in a config fails."""
    request = de.AnswerQueryRequest
    generation = request.AnswerGenerationSpec
    understanding = request.QueryUnderstandingSpec
    return request(
        serving_config=f"{ENGINES}/{app}/servingConfigs/default_search",
        query=de.Query(text=question),
        answer_generation_spec=generation(
            model_spec=generation.ModelSpec(model_version=model),
            prompt_spec=generation.PromptSpec(preamble=preamble or ""),
            include_citations=True,
            ignore_low_relevant_content=ignore_low_relevance,
        ),
        grounding_spec=request.GroundingSpec(include_grounding_supports=True),
        query_understanding_spec=understanding(
            query_rephraser_spec=understanding.QueryRephraserSpec(disable=not rephrase)
        ),
        search_spec=request.SearchSpec(
            search_params=request.SearchSpec.SearchParams(max_return_results=max_results),
        ),
    )


def to_record(response):
    """Reduce the API's JSON response to what the metrics and the demo need.

    It works on the logged JSON, so records can be rebuilt from a log without paying for the calls again.
    """
    answer = response["answer"]
    text = answer["answerText"]
    text_bytes = text.encode()  # the API counts positions in UTF-8 bytes, not characters
    chunks = [reference["chunkInfo"]["documentMetadata"] for reference in answer["references"]]
    article_ids = [article_id(chunk["document"]) for chunk in chunks]
    searches = [action for step in answer["steps"] for action in step["actions"] if "searchAction" in action]

    def cited_in(part):
        return unique(article_ids[int(source["referenceId"])] for source in part["sources"])

    return {
        "answer": text,
        "state": answer["state"],
        "skipped_reasons": answer["answerSkippedReasons"],
        "support_score": answer.get("groundingScore"),
        "claims": [
            {
                "text": text_bytes[int(claim["startIndex"]) : int(claim["endIndex"])].decode(),
                "support_score": claim.get("groundingScore"),  # missing when Google saw nothing to check
                "article_ids": cited_in(claim),
            }
            for claim in answer["groundingSupports"]
        ],
        "cited_ids": unique(i for citation in answer["citations"] for i in cited_in(citation)),
        "retrieved_ids": rank_articles(searches),
        "titles": {i: chunk["title"] for i, chunk in zip(article_ids, chunks, strict=True)},
        "searches": [search["searchAction"]["query"].strip() for search in searches],
    }


def rank_articles(searches):
    """Merge the results of all searches: every search's best article first, then every second best, and so on.

    The API's own list puts all of the first search's results ahead of the second's, which would rank the second
    search's best article sixth. Several chunks can share an article, so this is often shorter than max_results.
    """
    rankings = [
        [article_id(result["document"]) for result in search["observation"]["searchResults"]] for search in searches
    ]
    return unique(i for same_rank in zip_longest(*rankings) for i in same_rank if i)


def article_id(document_name):
    return document_name.rsplit("/", 1)[-1]


def unique(items):
    return list(dict.fromkeys(items))


@functools.cache
def client():
    return de.ConversationalSearchServiceClient()


def ask(question, config, run_id, question_id=None):
    """Ask one question, add the call to eval/runs/<run_id>.jsonl and return the record.

    Failed calls go to <run_id>.errors.jsonl, so the main log only ever holds answers.
    """
    request = build_request(question, **config)
    call = {
        "run_id": run_id,
        "question_id": question_id,
        "question": question,
        "asked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config,
        "request": to_json(request),
    }
    start = time.perf_counter()
    try:
        response = client().answer_query(request, timeout=TIMEOUT_SECONDS)
    except GoogleAPIError as error:
        seconds = round(time.perf_counter() - start, 2)
        log(f"{run_id}.errors", call | {"seconds": seconds, "error": f"{type(error).__name__}: {error}"})
        raise
    seconds = round(time.perf_counter() - start, 2)
    response = to_json(response)
    log(run_id, call | {"seconds": seconds, "response": response})
    return to_record(response) | {"seconds": seconds}


def log(name, call):
    RUNS.mkdir(exist_ok=True)
    with (RUNS / f"{name}.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(call, ensure_ascii=False) + "\n")


def to_json(message):
    return json.loads(type(message).to_json(message, use_integers_for_enums=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--run-id", default="manual")
    args = parser.parse_args()
    record = ask(args.question, load_config(args.config), args.run_id)
    print(json.dumps(record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
