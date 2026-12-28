"""E10, step 1: build the training and test data for the fine-tuned reranker. Runs on the Mac; no model runs here.

    uv run python eval/reranker_data.py          # show what's left to embed
    uv run python eval/reranker_data.py --run    # embed the training questions (about $0.03), then write the files

Writes three files to data/reranker/, for eval/reranker_train.py to read on the GPU machine:
- train.jsonl and held_out.jsonl: WixQA's machine-written questions, each with the best piece of its own article (the
  positive) and the best pieces of the articles embedding search ranks highest after it (the hard negatives).
- tune.jsonl: the 200 answerable tuning questions, each with every piece E9 ranked, so the scores compare directly.
"""

import argparse
import json
import random

import numpy as np
from answer import EVAL, RUNS
from embeddings import EMBEDDINGS, as_query, embed_missing, read_config, saved
from own_search import question_store
from rerank import RUN_ID, Candidates, article_of
from run_eval import read_jsonl

DATA = EVAL.parent / "data"
SYNTHETIC = DATA / "wixqa" / "wixqa_synthetic.jsonl"
OUT = DATA / "reranker"


def synthetic_questions():
    return [
        {"id": f"syn-{n:04d}", "question": row["question"], "article_id": row["article_ids"][0]}
        for n, row in enumerate(read_jsonl(SYNTHETIC), 1)
    ]


def passage(candidates, piece_id):
    """What the reranker reads for a piece: its article's title, then the piece."""
    return f"{candidates.titles[article_of(piece_id)]}\n{candidates.pieces[piece_id]}"


def best_piece(candidates, scores, article):
    return max(candidates.piece_ids[article], key=lambda piece_id: scores[candidates.row[piece_id]])


def training_group(candidates, question, vector, config):
    """The positive and the hard negatives for one question, each the best-matching piece of its article."""
    scores = candidates.search.matrix @ vector
    ranked = candidates.search.rank(scores, config["candidates"])
    negatives = [article for article in ranked if article != question["article_id"]][: config["negatives"]]
    position = ranked.index(question["article_id"]) + 1 if question["article_id"] in ranked else None
    return {
        "id": question["id"],
        "query": question["question"],
        "positive": passage(candidates, best_piece(candidates, scores, question["article_id"])),
        "negatives": [passage(candidates, best_piece(candidates, scores, article)) for article in negatives],
        "embedding_rank": position,  # where embedding search put the right article, for comparison
    }


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="rerank-finetuned")
    parser.add_argument("--run", action="store_true", help="embed the missing training questions (costs money)")
    args = parser.parse_args()
    config = read_config(args.config)
    search_config = read_config(config["embeddings_from"])
    questions = synthetic_questions()
    store = EMBEDDINGS / f"synthetic-{question_store(search_config).name}"
    missing = [question for question in questions if question["id"] not in saved(store)]
    if missing:
        print(f"{len(missing)} training questions to embed, about ${len(missing) * 22 * 0.2 / 1e6:.2f}")
        if not args.run:
            return
        embed_missing(missing, [as_query(question["question"]) for question in missing], store, search_config)
    vectors = saved(store)

    candidates = Candidates(search_config)
    candidates.row = {piece_id: n for n, piece_id in enumerate(candidates.search.piece_ids)}
    groups = [training_group(candidates, q, np.asarray(vectors[q["id"]]), config) for q in questions]
    random.Random(10).shuffle(groups)
    cut = round(len(groups) * config["held_out"])
    write_jsonl(OUT / "held_out.jsonl", groups[:cut])
    write_jsonl(OUT / "train.jsonl", groups[cut:])

    tune = {question["id"]: question for question in read_jsonl(EVAL / "sets" / "tune.jsonl")}
    rows = [
        {
            "question_id": row["question_id"],
            "query": tune[row["question_id"]]["question"],
            "candidates": row["candidates"],
            "records": [{"id": piece_id, "text": passage(candidates, piece_id)} for piece_id in row["scores"]],
        }
        for row in read_jsonl(RUNS / f"{RUN_ID}.jsonl")
    ]
    write_jsonl(OUT / "tune.jsonl", rows)
    ranks = [group["embedding_rank"] for group in groups]
    print(f"{len(groups) - cut} training and {cut} held-out questions, {len(rows)} tuning questions, "
          f"{sum(len(row['records']) for row in rows)} tuning pieces")
    print(f"embedding search put the right article first for {sum(rank == 1 for rank in ranks)} of {len(ranks)}, "
          f"and outside the top {config['candidates']} for {sum(rank is None for rank in ranks)}")


if __name__ == "__main__":
    main()
