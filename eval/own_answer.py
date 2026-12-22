"""E7, answer half: our embedding search finds the articles, and Gemini writes the answer from them.

    uv run python eval/own_answer.py                    # show how many questions are left and what they would cost
    uv run python eval/own_answer.py --run 5            # answer 5 of them, to measure the cost (costs money)
    uv run python eval/own_answer.py --run              # answer the rest
    uv run python eval/own_answer.py --judge            # judge the refusals and score the pass marks (costs a little)
    uv run python eval/own_answer.py "my question"      # answer one question

Each answer is logged to eval/runs/<config>_tune_1.jsonl with a record in the same format as answer.py's, so
compare_runs.py and compare_pairs.py can read it. A stopped run carries on where it left off.
"""

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from functools import partial

import numpy as np
from answer import EVAL, RUNS, unique
from compare_graders import GOOD, log_in_parallel
from compare_runs import MANY, answers, judged, opens_with_gap
from embeddings import all_pieces, as_query, client, embed, read_config, saved, store, with_retries
from google.genai import types
from graders import HTML, article_text, judge_refusal, source_articles
from metrics import all_at
from own_search import EmbeddingSearch
from run_eval import RESULTS, read_jsonl

# USD per million tokens, input and output. Thinking is billed as output.
PRICES = {"gemini-3.5-flash": (1.50, 9.00)}
AT_ONCE = 4
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def source_text(html, pieces, scores, config):
    """What the writer reads for one article: all of it, or its best-matching pieces, in order, when it's long."""
    text = article_text(html)
    if len(text.split()) <= config["long_article_words"]:
        return text
    best = sorted(range(len(pieces)), key=lambda n: -scores[n])[: config["long_article_pieces"]]
    return "\n".join([text.splitlines()[0], *(f"… {pieces[n]}" for n in sorted(best))])


def cited(answer, article_ids):
    """The articles an answer cites as [2] or [1, 3], in order of first citation."""
    numbers = (int(n) for group in CITATION.findall(answer) for n in group.split(","))
    return unique(article_ids[n - 1] for n in numbers if 1 <= n <= len(article_ids))


def prompt(question, sources):
    articles = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(sources, 1))
    return f"## Help articles\n\n{articles}\n\n## Customer's question\n\n{question}"


class Pipeline:
    def __init__(self, config):
        self.config = config
        search_config = read_config(config["embeddings_from"])
        self.search_config = search_config
        self.search = EmbeddingSearch(saved(store(search_config)))
        self.pieces = {row["id"]: row["text"] for row in all_pieces(search_config["piece_words"])}
        self.rows = defaultdict(list)  # article ID -> its rows in the search matrix, in piece order
        for row, piece_id in sorted(enumerate(self.search.piece_ids), key=lambda pair: int(pair[1].split(":")[1])):
            self.rows[piece_id.split(":")[0]].append(row)

    def ask(self, question):
        started = time.perf_counter()
        sc = self.search_config
        vector = np.asarray(embed([as_query(question)], sc["embedding_model"], sc["dimensions"])[0])
        embedded = time.perf_counter() - started
        scores = self.search.matrix @ vector
        article_ids = self.search.rank(scores, self.config["articles"])
        sources = [
            source_text(
                (HTML / f"{i}.html").read_text(encoding="utf-8"),
                [self.pieces[self.search.piece_ids[row]] for row in self.rows[i]],
                [float(scores[row]) for row in self.rows[i]],
                self.config,
            )
            for i in article_ids
        ]
        response = with_retries(
            lambda: client().models.generate_content(
                model=self.config["writer"],
                contents=prompt(question, sources),
                config=types.GenerateContentConfig(system_instruction=self.config["instructions"]),
            )
        )
        usage = response.usage_metadata
        tokens = {
            "input": usage.prompt_token_count,
            "output": usage.candidates_token_count or 0,
            "thinking": usage.thoughts_token_count or 0,
        }
        price_in, price_out = PRICES[self.config["writer"]]
        text = response.text or ""
        record = {
            "answer": text,
            "state": "SUCCEEDED" if text else "FAILED",
            "skipped_reasons": [],
            "support_score": None,
            "claims": [],
            "cited_ids": cited(text, article_ids),
            "retrieved_ids": article_ids,
            "titles": {i: source.splitlines()[0] for i, source in zip(article_ids, sources, strict=True)},
            "searches": [question],
        }
        return {
            "seconds": round(time.perf_counter() - started, 2),
            "seconds_embedding": round(embedded, 2),
            "tokens": tokens,
            "usd": (tokens["input"] * price_in + (tokens["output"] + tokens["thinking"]) * price_out) / 1e6,
            "record": record,
        }


def answer_missing(pipeline, questions, run_id, name):
    client()  # made once here, because threads that each make their own client close each other's
    path = RUNS / f"{run_id}.jsonl"
    with ThreadPoolExecutor(AT_ONCE) as pool, path.open("a", encoding="utf-8") as log:
        running = {pool.submit(pipeline.ask, q["question"]): q for q in questions}
        for number, done in enumerate(as_completed(running), 1):
            question = running[done]
            call = {"run_id": run_id, "question_id": question["id"], "question": question["question"],
                    "asked_at": datetime.now(UTC).isoformat(timespec="seconds"), "config": name}
            if error := done.exception():
                print(f"{question['id']} failed: {type(error).__name__}: {str(error)[:200]}", flush=True)
                with (RUNS / f"{run_id}.errors.jsonl").open("a", encoding="utf-8") as errors:
                    errors.write(json.dumps(call | {"error": f"{type(error).__name__}: {error}"}) + "\n")
                continue
            log.write(json.dumps(call | done.result(), ensure_ascii=False) + "\n")
            log.flush()
            print(f"{number}/{len(running)} {question['id']}", flush=True)


def percentile(values, share):
    return round(statistics.quantiles(values, n=100)[share - 1], 2) if len(values) > 1 else None


def summarise(config, questions, run_id):
    ours, theirs = answers(run_id), answers(config["compare_with"])
    asked = [q for q in questions if q["id"] in ours]
    answerable = [q for q in asked if q["answerable"]]
    unanswerable = [q for q in asked if not q["answerable"]]
    our_verdicts, their_verdicts = judged(run_id), judged(config["compare_with"])
    calls = {call["question_id"]: call for call in read_jsonl(RUNS / f"{run_id}.jsonl")}
    their_calls = {call["question_id"]: call for call in read_jsonl(RUNS / f"{config['compare_with']}.jsonl")}

    def refusals(verdicts):
        return sum(verdicts[q["id"]]["verdict"] in GOOD for q in unanswerable if q["id"] in verdicts)

    def found(records, depth):
        return sum(all_at(depth, records[q["id"]]["retrieved_ids"], q["article_ids"]) for q in answerable)

    seconds = [calls[q["id"]]["seconds"] for q in asked]
    their_seconds = [their_calls[q["id"]]["seconds"] for q in asked]
    usd = [calls[q["id"]]["usd"] for q in asked]
    return {
        "questions": len(asked),
        "proper refusals (judge)": {"ours": refusals(our_verdicts), "rephrasing off": refusals(their_verdicts),
                                    "judged": sum(q["id"] in our_verdicts for q in unanswerable)},
        "answerable answers opening with a gap": {
            "ours": sum(opens_with_gap(ours[q["id"]]["answer"]) for q in answerable),
            "rephrasing off": sum(opens_with_gap(theirs[q["id"]]["answer"]) for q in answerable),
            "questions": len(answerable),
        },
        "every needed article given to the writer": {
            "ours": found(ours, MANY), "rephrasing off": found(theirs, MANY), "questions": len(answerable),
        },
        "answers citing nothing": sum(not ours[q["id"]]["cited_ids"] for q in answerable),
        "usd per answer": round(statistics.mean(usd), 5),
        "tokens per answer": {key: round(statistics.mean(calls[q["id"]]["tokens"][key] for q in asked))
                              for key in ("input", "output", "thinking")},
        "seconds p50, p95": {"ours": [percentile(seconds, 50), percentile(seconds, 95)],
                             "rephrasing off": [percentile(their_seconds, 50), percentile(their_seconds, 95)]},
        "seconds embedding the question, p50": percentile([calls[q["id"]]["seconds_embedding"] for q in asked], 50),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--config", default="embedding-answer")
    parser.add_argument("--run", nargs="?", const=0, type=int, metavar="QUESTIONS",
                        help="answer the missing questions (costs money); give a number to answer only that many")
    parser.add_argument("--judge", action="store_true", help="judge the refusals not judged yet (costs a little)")
    args = parser.parse_args()
    config = read_config(args.config)
    pipeline = Pipeline(config)

    if args.question:
        result = pipeline.ask(args.question)
        print(result["record"]["answer"], "\n")
        for i in result["record"]["retrieved_ids"]:
            print(("cited  " if i in result["record"]["cited_ids"] else "       ") + result["record"]["titles"][i])
        print(f"\n{result['seconds']} s, ${result['usd']:.4f}, tokens {result['tokens']}")
        return

    run_id = f"{args.config}_tune_1"
    tune = {q["id"]: q for q in read_jsonl(EVAL / "sets" / "tune.jsonl")}
    questions = [tune[i] for i in config["questions"]]
    done = answers(run_id)
    missing = [q for q in questions if q["id"] not in done]
    print(f"{len(done)} of {len(questions)} answered, {len(missing)} left")
    if missing and args.run is not None:
        answer_missing(pipeline, missing[: args.run or None], run_id, args.config)

    if args.judge:
        verdicts, records = judged(run_id), answers(run_id)
        jobs = {
            q["id"]: partial(judge_refusal, q, source_articles(q, records[q["id"]]["cited_ids"]),
                             records[q["id"]]["answer"])
            for q in questions
            if not q["answerable"] and q["id"] in records and q["id"] not in verdicts
        }
        if jobs:
            log_in_parallel(jobs, RUNS / f"judged_{run_id}.jsonl")

    if answers(run_id):
        result = summarise(config, questions, run_id)
        (RESULTS / f"{run_id}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
