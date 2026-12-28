"""E9: rerank the embedding search's candidates with Google's ranking model, and score it on the tuning set.

    uv run python eval/rerank.py               # show what's left to rank and its cost, and the scores so far
    uv run python eval/rerank.py --run 5       # rank 5 questions (costs money: $1 per 1,000 queries)
    uv run python eval/rerank.py --run         # rank the rest

Embedding search (as in best) picks the candidate articles. The ranking model reads the question with each of their
pieces and scores how well the piece answers it, and an article scores as its best piece. Each question's call is logged
to eval/runs/rerank_tune_1.jsonl, so a run can stop and resume, and the scores are recomputed from the log for free.
"""

import argparse
import functools
import json
import math
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np
from answer import EVAL, RUNS
from compare_runs import changes
from embeddings import all_pieces, pieces_file, read_config, saved, store, with_retries
from google.cloud import discoveryengine_v1 as de
from keyword_search import CORPUS
from metrics import all_at, hit_at, sign_test
from own_search import STILL_MISSED, EmbeddingSearch, question_store
from run_eval import RESULTS, read_jsonl

PROJECT = "support-rag-eval"
RANKING_CONFIG = f"projects/{PROJECT}/locations/global/rankingConfigs/default_ranking_config"
RECORDS_PER_QUERY = 100  # billing: a query is up to 100 records, and each 100 more counts as one more
RUN_ID = "rerank_tune_1"
SMALLER_POOL = 20  # also reported: reranking only the top 20 candidates, from the same per-piece scores


def queries_billed(records):
    return max(1, math.ceil(records / RECORDS_PER_QUERY))


def article_of(piece_id):
    return piece_id.rsplit(":", 1)[0]


def reranked(piece_scores, candidates):
    """The candidates in order of their best piece's ranking score. Ties keep the embedding search's order."""
    best = {}
    for piece_id, score in piece_scores.items():
        article = article_of(piece_id)
        best[article] = max(best.get(article, -math.inf), score)
    position = {article: n for n, article in enumerate(candidates)}
    return sorted(candidates, key=lambda article: (-best.get(article, -math.inf), position[article]))


def within(piece_scores, candidates):
    """Only the scores of these candidates' pieces."""
    keep = set(candidates)
    return {piece_id: score for piece_id, score in piece_scores.items() if article_of(piece_id) in keep}


class Candidates:
    """The embedding search best uses, with each article's pieces and title, to build the ranking records."""

    def __init__(self, search_config):
        self.search = EmbeddingSearch(saved(store(search_config)))
        path = pieces_file(search_config["piece_words"])
        self.pieces = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else {row["id"]: row["text"] for row in all_pieces(search_config["piece_words"])}
        )
        self.titles = {article["id"]: article["title"] for article in read_jsonl(CORPUS)}
        self.piece_ids = defaultdict(list)
        for piece_id in self.search.piece_ids:
            self.piece_ids[article_of(piece_id)].append(piece_id)

    def articles(self, vector, n):
        return self.search.search(vector, n)

    def records(self, articles):
        return [
            de.RankingRecord(id=piece_id, title=self.titles[article], content=self.pieces[piece_id])
            for article in articles
            for piece_id in self.piece_ids[article]
        ]


@functools.cache
def client():
    return de.RankServiceClient()


def rank(question, records, model):
    """Ranking scores for every record, keyed by record ID."""
    request = de.RankRequest(
        ranking_config=RANKING_CONFIG,
        model=model,
        query=question,
        records=records,
        ignore_record_details_in_response=True,
    )
    response = with_retries(lambda: client().rank(request=request))
    return {record.id: record.score for record in response.records}


def rank_missing(questions, config, candidates, vectors, log, limit=None):
    done = {row["question_id"] for row in read_jsonl(log)}
    missing = [question for question in questions if question["id"] not in done][:limit]
    for number, question in enumerate(missing, 1):
        articles = candidates.articles(np.asarray(vectors[question["id"]]), config["candidates"])
        records = candidates.records(articles)
        started = time.perf_counter()
        scores = rank(question["question"], records, config["ranker"])
        row = {
            "question_id": question["id"],
            "ranked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": config["ranker"],
            "candidates": articles,
            "records": len(records),
            "queries": queries_billed(len(records)),
            "seconds": round(time.perf_counter() - started, 3),
            "scores": scores,
        }
        if len(scores) != len(records):
            raise SystemExit(f"{question['id']}: {len(records)} records sent, {len(scores)} scored")
        with log.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
        print(f"{number}/{len(missing)} {question['id']}: {len(records)} records, {row['seconds']} s")


def score(config, questions, rows):
    """Every needed article (all@k) and any needed article (hit@k), for embedding search and the two reranked lists."""
    logged = {row["question_id"]: row for row in rows}
    questions = [question for question in questions if question["id"] in logged]
    lists = {}
    for question in questions:
        row = logged[question["id"]]
        pool = row["candidates"][:SMALLER_POOL]
        lists[question["id"]] = {
            "embedding": row["candidates"],
            "reranked": reranked(row["scores"], row["candidates"]),
            f"reranked, top {SMALLER_POOL} only": reranked(within(row["scores"], pool), pool),
        }
    methods = list(next(iter(lists.values()))) if lists else []

    def found(measure, method, k, *, multi_article=False):
        return {
            question["id"]: measure(k, lists[question["id"]][method], question["article_ids"])
            for question in questions
            if len(question["article_ids"]) > 1 or not multi_article
        }

    def versus(before, after):
        result = changes(before, after)
        result["sign test p"] = round(sign_test(len(result["gained"]), len(result["lost"])), 4)
        return result

    depths = config["depths"]
    seconds = sorted(row["seconds"] for row in rows)
    return {
        "questions": len(questions),
        "every needed article": {m: {k: sum(found(all_at, m, k).values()) for k in depths} for m in methods},
        "any needed article": {m: {k: sum(found(hit_at, m, k).values()) for k in depths} for m in methods},
        "every needed article, multi-article questions": {
            m: {k: sum(found(all_at, m, k, multi_article=True).values()) for k in depths} for m in methods
        },
        "A: reranked top 5, against 170 (embedding top 8: 173)": sum(found(all_at, "reranked", 5).values()),
        "B: reranked top 8 against embedding top 8": versus(
            found(all_at, "embedding", 8), found(all_at, "reranked", 8)
        ),
        "reranked top 5 against embedding top 8": versus(found(all_at, "embedding", 8), found(all_at, "reranked", 5)),
        "reranked top 5 against embedding top 5": versus(found(all_at, "embedding", 5), found(all_at, "reranked", 5)),
        "still missed by google (docs/failures.md), ranks of the needed articles": {
            question["id"]: {
                m: [lists[question["id"]][m].index(i) + 1 if i in lists[question["id"]][m] else None
                    for i in question["article_ids"]]
                for m in ("embedding", "reranked")
            }
            for question in questions
            if question["id"] in STILL_MISSED
        },
        "seconds per ranking call, p50 and p95": [
            round(statistics.median(seconds), 3),
            round(seconds[min(len(seconds) - 1, math.ceil(0.95 * len(seconds)) - 1)], 3),
        ] if seconds else None,
        "records per question, median": statistics.median(row["records"] for row in rows) if rows else None,
        "usd": round(sum(row["queries"] for row in rows) * config["usd_per_query"], 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="rerank")
    parser.add_argument("--run", nargs="?", type=int, const=0, help="rank the missing questions, or only N of them")
    parser.add_argument("--run-id", default=RUN_ID, help="score another log, such as one from eval/reranker_train.py")
    args = parser.parse_args()
    config = read_config(args.config)
    search_config = read_config(config["embeddings_from"])
    questions = [question for question in read_jsonl(EVAL / "sets" / "tune.jsonl") if question["answerable"]]
    if args.run_id != RUN_ID and args.run is not None:
        raise SystemExit("--run only ranks with Google's ranker; other logs come from eval/reranker_train.py")
    log = RUNS / f"{args.run_id}.jsonl"
    rows = read_jsonl(log)
    left = len(questions) - len({row["question_id"] for row in rows})
    print(f"{args.run_id}: {len(questions) - left} of {len(questions)} ranked, {left} left")
    if left and args.run is None and args.run_id == RUN_ID:
        print(f"about ${left * config['usd_per_query'] * 1.05:.2f} to rank them; add --run to start")
    if left and args.run is not None:
        vectors = saved(question_store(search_config))
        rank_missing(questions, config, Candidates(search_config), vectors, log, args.run or None)
        rows = read_jsonl(log)
    if rows:
        result = score(config, questions, rows)
        out = RESULTS / f"{args.run_id}.json"
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in result.items() if "still missed" not in key}, indent=2))


if __name__ == "__main__":
    main()
