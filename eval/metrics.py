"""Step 3.2: score each answer, then summarise the run.

These scores come from the logged responses, so they're free to recompute. Judging whether an answer is correct or
complete needs a grader, which has to agree with eval/hand_grades.jsonl first.
"""

import math
import statistics


def hit_at(k, retrieved_ids, article_ids):
    """Was any needed article in the top k?"""
    return any(i in retrieved_ids[:k] for i in article_ids)


def all_at(k, retrieved_ids, article_ids):
    """Was every needed article in the top k?"""
    return all(i in retrieved_ids[:k] for i in article_ids)


def sign_test(gained, lost):
    """Two-sided exact sign test: how often a split at least this uneven happens if gains and losses were equally likely."""
    n = gained + lost
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n
    return min(1.0, 2 * tail)


def citation_accuracy(cited_ids, article_ids):
    """Share of cited articles that are on the expected list. Strict: a useful article that isn't listed counts as wrong."""
    return sum(i in article_ids for i in cited_ids) / len(cited_ids) if cited_ids else None


def lowest_claim_score(claims):
    """The weakest claim. A made-up one can hide in a good overall support score."""
    return min((claim["support_score"] for claim in claims if claim["support_score"] is not None), default=None)


def score(question, record):
    """One row of results. Retrieval and citations only apply when the articles hold an answer."""
    needed = question["article_ids"]
    found = record["retrieved_ids"]
    answerable = question["answerable"]
    return {
        "question_id": question["id"],
        "category": question["category"],
        "answerable": answerable,
        "needed_articles": len(needed),
        "retrieved_articles": len(found),
        "searches": len(record["searches"]),
        "hit@5": hit_at(5, found, needed) if answerable else None,
        "all@5": all_at(5, found, needed) if answerable else None,
        "hit@10": hit_at(10, found, needed) if answerable else None,
        "all@10": all_at(10, found, needed) if answerable else None,
        "citation_accuracy": citation_accuracy(record["cited_ids"], needed) if answerable else None,
        "support_score": record["support_score"],
        "lowest_claim_score": lowest_claim_score(record["claims"]),
        "skipped": bool(record["skipped_reasons"]),
        "seconds": record["seconds"],
    }


def mean(rows, column):
    values = [row[column] for row in rows if row[column] is not None]
    return round(statistics.mean(values), 3) if values else None


def summarise(rows):
    answerable = [row for row in rows if row["answerable"]]
    multi_article = [row for row in answerable if row["needed_articles"] > 1]
    unanswerable = [row for row in rows if not row["answerable"]]
    retrieval = ["hit@5", "all@5", "hit@10", "all@10"]
    seconds = [row["seconds"] for row in rows]
    return {
        "questions": len(rows),
        "answerable": {"questions": len(answerable)}
        | {column: mean(answerable, column) for column in [*retrieval, "citation_accuracy", "support_score"]},
        "multi_article": {"questions": len(multi_article)}
        | {column: mean(multi_article, column) for column in retrieval},
        "unanswerable": {"questions": len(unanswerable), "support_score": mean(unanswerable, "support_score")},
        "skipped": sum(row["skipped"] for row in rows),
        "seconds_p50": round(statistics.median(seconds), 2),
        "seconds_p95": round(statistics.quantiles(seconds, n=20, method="inclusive")[-1], 2),
    }
