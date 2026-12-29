"""Follow-up questions: rewrite "and how do I remove it?" as a question that can be searched on its own.

    uv run python eval/follow_ups.py            # show how many test conversations are left, and the cost
    uv run python eval/follow_ups.py --run      # rewrite and search them (costs about 2 cents)

The demo uses standalone() for every message after the first. The test scores the search on 20 conversations
(eval/follow_ups.yaml), with the pass mark in eval/search_configs/follow-ups.yaml. Rewrites are logged to
eval/runs/follow-ups_tune_1.jsonl, so a stopped run carries on and a finished one is rescored for free.
"""

import argparse
import json

import numpy as np
import yaml
from answer import EVAL, RUNS, log
from embeddings import as_query, client, embed, http_options, read_config, with_retries
from google.genai import types
from metrics import all_at
from observability import generation, record_generation
from prices import most_call_usd, usage_and_cost
from run_eval import RESULTS, read_jsonl

RUN_ID = "follow-ups_tune_1"
CASES = EVAL / "follow_ups.yaml"
TOP = 8  # how many articles best gives the writer
USD_PER_CASE = 0.001


def conversation(history):
    return "\n\n".join(f"Customer: {turn['question']}\n\nAssistant: {turn['answer']}" for turn in history)


def most_rewrite_usd(config, max_history_chars):
    # The newest message is on top of the history, and 1,000 characters is twice the longest the demo takes.
    return most_call_usd(config["model"], config["instructions"], max_history_chars + 1000, config["max_output_tokens"])


def standalone(question, history, config, timeout_seconds=None):
    """(the question to search for, what the rewrite cost in USD)."""
    model = config["model"]
    with generation(model, "rewrite") as span:
        response = with_retries(
            lambda: client().models.generate_content(
                model=model,
                contents=f"## Conversation\n\n{conversation(history)}\n\n## Newest message\n\n{question}",
                config=types.GenerateContentConfig(
                    system_instruction=config["instructions"],
                    thinking_config=types.ThinkingConfig(thinking_level=config["thinking_level"].upper()),
                    max_output_tokens=config["max_output_tokens"],
                    http_options=http_options(timeout_seconds),
                ),
            )
        )
        tokens, usd = usage_and_cost(response.usage_metadata, model)
        record_generation(span, response, model, tokens, usd)
    return " ".join((response.text or "").split()) or question, usd


def score(cases, rewritten, questions, search):
    """Which of the three searches finds every needed article, for each conversation. search(texts) ranks articles."""
    texts = {
        "as typed": [case["follow_up"] for case in cases],
        "rewritten": [rewritten[case["same_as"]] for case in cases],
        "the tuning question": [questions[case["same_as"]]["question"] for case in cases],
    }
    found = {
        name: {
            case["same_as"]: all_at(TOP, ranking, questions[case["same_as"]]["article_ids"])
            for case, ranking in zip(cases, search(queries), strict=True)
        }
        for name, queries in texts.items()
    }
    totals = {name: sum(results.values()) for name, results in found.items()}
    return {
        "conversations": len(cases),
        f"every needed article in the top {TOP}": totals,
        "passed": {
            "at most 2 fewer than the tuning question": totals["rewritten"] >= totals["the tuning question"] - 2,
            "at least 4 more than as typed": totals["rewritten"] >= totals["as typed"] + 4,
        },
        "missed after rewriting": [i for i, ok in found["rewritten"].items() if not ok],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="rewrite and search the conversations (costs money)")
    args = parser.parse_args()
    config = read_config("follow-ups")
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))
    done = {call["question_id"]: call["rewritten"] for call in read_jsonl(RUNS / f"{RUN_ID}.jsonl")}
    missing = [case for case in cases if case["same_as"] not in done]
    print(f"{len(cases) - len(missing)} of {len(cases)} rewritten, about ${len(missing) * USD_PER_CASE:.2f} for the rest")
    if not args.run:
        print("add --run to rewrite the rest, and search with all of them (under a cent)")
        return
    for case in missing:
        history = [{"question": case["question"], "answer": case["answer"]}]
        rewritten, usd = standalone(case["follow_up"], history, config)
        log(RUN_ID, {"question_id": case["same_as"], "follow_up": case["follow_up"], "rewritten": rewritten, "usd": usd})
        done[case["same_as"]] = rewritten
        print(f"{case['follow_up']}  ->  {rewritten}")

    from embeddings import saved, store
    from own_search import EmbeddingSearch

    search_config = read_config(read_config("best")["embeddings_from"])
    index = EmbeddingSearch(saved(store(search_config)))

    def search(queries):
        vectors = embed([as_query(q) for q in queries], search_config["embedding_model"], search_config["dimensions"])
        return [index.search(np.asarray(vector), TOP) for vector in vectors]

    questions = {q["id"]: q for q in read_jsonl(EVAL / "sets" / "tune.jsonl")}
    result = score(cases, done, questions, search)
    (RESULTS / f"{RUN_ID}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
