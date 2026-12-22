"""E7, search half: our own search pipeline, scored for free against Google's search on the tuning set.

    uv run python eval/own_search.py                       # score it, once the articles and questions are embedded
    uv run python eval/own_search.py --run                 # embed the tuning questions first (under a cent)
    uv run python eval/own_search.py "connect my domain"   # show the best matches for one question

Keyword search (BM25) and embedding search each rank the articles. Reciprocal rank fusion combines the two lists:
an article gets 1 / (60 + rank) from each list it appears in, so one ranked high by either method rises to the top.
Embed the articles first with eval/embeddings.py.
"""

import argparse
import json
import time
from collections import defaultdict

import numpy as np
from answer import EVAL
from compare_runs import MANY, answers, changes
from embeddings import EMBEDDINGS, all_pieces, as_query, embed, embed_missing, read_config, saved, store
from keyword_search import CORPUS, KeywordSearch
from metrics import all_at, hit_at, sign_test
from run_eval import RESULTS, read_jsonl

# The search failures in docs/failures.md that Google's search still misses with rephrasing off.
STILL_MISSED = ["sim-0186", "sim-0104", "sim-0169", "sim-0066", "sim-0004", "sim-0138", "sim-0197"]
# The questions where rephrasing off lost the article and the old setup won the blind pick.
LOST_BY_REPHRASING_OFF = ["sim-0001", "sim-0156", "sim-0179"]


class EmbeddingSearch:
    """Ranks articles by their best piece: the one whose embedding points the same way as the question's."""

    def __init__(self, vectors):
        self.piece_ids = list(vectors)
        self.articles = [piece_id.split(":")[0] for piece_id in self.piece_ids]
        self.matrix = np.stack([vectors[piece_id] for piece_id in self.piece_ids])

    def search(self, query_vector, limit=10):
        return self.rank(self.matrix @ query_vector, limit)

    def rank(self, scores, limit):
        """The articles in order of their best piece's score."""
        order = np.argsort(-scores)
        best = []
        for number in order:
            if self.articles[number] not in best:
                best.append(self.articles[number])
                if len(best) == limit:
                    break
        return best


def fuse(rankings, k=60):
    """Reciprocal rank fusion: add 1 / (k + rank) for every list an article is in, best total first."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, article in enumerate(ranking, start=1):
            scores[article] += 1 / (k + rank)
    return sorted(scores, key=lambda article: -scores[article])


class OwnSearch:
    def __init__(self, config):
        self.config = config
        self.keyword = KeywordSearch(read_jsonl(CORPUS))
        vectors = saved(store(config))
        expected = len(all_pieces(config["piece_words"]))
        if len(vectors) != expected:
            raise SystemExit(f"{len(vectors)} of {expected} pieces embedded: run eval/embeddings.py --run first")
        self.embedding = EmbeddingSearch(vectors)

    def rankings(self, question, query_vector):
        """The keyword, embedding and fused rankings for one question."""
        n = self.config["candidates"]
        keyword = self.keyword.search(question, limit=n)
        embedding = self.embedding.search(query_vector, limit=n)
        fused = fuse([keyword, embedding], self.config["rrf_k"])
        return {"keyword": keyword, "embedding": embedding, "hybrid": fused}


def question_store(config):
    return EMBEDDINGS / f"questions-{config['embedding_model']}-{config['dimensions']}.jsonl"


def score(config, questions, search, query_vectors):
    k = config["top_k"]
    google = {qid: record["retrieved_ids"] for qid, record in answers(config["compare_with"]).items()}
    answerable = [q for q in questions if q["answerable"]]
    started = time.perf_counter()
    ranked = {q["id"]: search.rankings(q["question"], query_vectors[q["id"]]) for q in answerable}
    milliseconds = (time.perf_counter() - started) / len(answerable) * 1000

    def found(measure, method, *, multi_article=False, same_count=False):
        """With same_count, each question gets as many articles as Google's search gave the bot for it (8 on average)."""
        def depth(q):
            return MANY if method == "google" else len(google[q["id"]]) if same_count else k

        return {
            q["id"]: measure(depth(q), google[q["id"]] if method == "google" else ranked[q["id"]][method],
                             q["article_ids"])
            for q in answerable
            if len(q["article_ids"]) > 1 or not multi_article
        }

    def against_google(method, *, same_count=False):
        versus = changes(found(all_at, "google"), found(all_at, method, same_count=same_count))
        versus["sign test p"] = round(sign_test(len(versus["gained"]), len(versus["lost"])), 4)
        return versus

    methods = ["google", "keyword", "embedding", "hybrid"]
    summary = {
        f"every needed article in the top {k}": {m: sum(found(all_at, m).values()) for m in methods},
        f"a needed article in the top {k}": {m: sum(found(hit_at, m).values()) for m in methods},
        "every needed article, multi-article questions": {
            m: sum(found(all_at, m, multi_article=True).values()) for m in methods
        },
        "every needed article, as many articles as google gave": {
            m: sum(found(all_at, m, same_count=True).values()) for m in methods
        },
    }

    def case(qid):
        needed = next(q for q in answerable if q["id"] == qid)["article_ids"]
        row = {m: all_at(MANY if m == "google" else k, google[qid] if m == "google" else ranked[qid][m], needed)
               for m in methods}
        for m in ("embedding", "hybrid"):
            row[f"{m} ranks"] = [ranked[qid][m].index(i) + 1 if i in ranked[qid][m] else None for i in needed]
        return row

    return {
        "questions": len(answerable),
        "summary": summary,
        "hybrid against google (the pass mark)": against_google("hybrid"),
        "embedding against google": against_google("embedding"),
        "embedding against google, as many articles as google gave": against_google("embedding", same_count=True),
        "still missed by google (docs/failures.md)": {qid: case(qid) for qid in STILL_MISSED},
        "lost by rephrasing off": {qid: case(qid) for qid in LOST_BY_REPHRASING_OFF},
        "search time per question, ms (embedding the question not included)": round(milliseconds, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--config", default="hybrid")
    parser.add_argument("--run", action="store_true", help="embed the tuning questions that are missing (costs money)")
    args = parser.parse_args()
    config = read_config(args.config)
    search = OwnSearch(config)

    if args.question:
        started = time.perf_counter()
        vector = np.asarray(embed([as_query(args.question)], config["embedding_model"], config["dimensions"])[0])
        print(f"question embedded in {time.perf_counter() - started:.2f} s")
        titles = {article["id"]: article["title"] for article in read_jsonl(CORPUS)}
        result = search.rankings(args.question, vector)
        for article in result["hybrid"][: config["top_k"]]:
            ranks = {m: result[m].index(article) + 1 if article in result[m] else "-" for m in ("keyword", "embedding")}
            print(f"{titles[article]}  (keyword {ranks['keyword']}, embedding {ranks['embedding']})")
        return

    questions = read_jsonl(EVAL / "sets" / "tune.jsonl")
    path = question_store(config)
    missing = [q for q in questions if q["id"] not in saved(path)]
    if missing:
        print(f"{len(missing)} questions to embed")
        if not args.run:
            return
        embed_missing([{"id": q["id"]} for q in missing], [as_query(q["question"]) for q in missing], path, config)
    query_vectors = saved(path)
    result = score(config, questions, search, query_vectors)
    out = RESULTS / f"own-search-{args.config}_tune.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    for key, versus in result.items():
        if key.endswith(("against google", "(the pass mark)", "as google gave")):
            print(f"{key}: {versus['after']} against {versus['before']}, {len(versus['gained'])} gained, "
                  f"{len(versus['lost'])} lost, p = {versus['sign test p']}")
    print(f"gained and lost lists, and the named cases, in {out.relative_to(EVAL.parent)}")


if __name__ == "__main__":
    main()
