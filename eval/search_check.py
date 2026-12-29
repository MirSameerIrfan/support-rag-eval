"""The search regression check that runs on every pull request, for free: did a change make search worse?

    uv run python eval/search_check.py                   # check; needs ingest/download.py and ingest/build_kb.py first
    uv run python eval/search_check.py --save-vectors    # save best's embeddings small enough for git, so CI has them

It compares today's code with the numbers in eval/search_check.json, which come from the results in eval/results/:

- The article pieces must be exactly the ones that were embedded. A change to the cleaning or the splitting would leave
  the saved embeddings pointing at text that no longer exists, and nothing else would notice.
- Keyword search must find at least as much as before on the 200 answerable tuning questions. It uses the articles, the
  test set and the metrics, but no embeddings.
- best's own search must too. It needs the embeddings: the full ones in data/embeddings/ on the machine that made them,
  or the small copy from --save-vectors. Without either, the check says it was skipped.

It can't see a change in Google's embedding model, because it never calls it.
"""

import argparse
import hashlib
import json
import sys

import numpy as np
from answer import EVAL
from embeddings import all_pieces, as_document, read_config, saved, store
from keyword_search import CORPUS, KeywordSearch
from metrics import all_at, hit_at
from own_search import EmbeddingSearch, question_store
from run_eval import read_jsonl

EXPECTED = EVAL / "search_check.json"
VECTORS = EVAL / "search_vectors.npz"
BEST = "best's search, every needed article in the top 8"


def fingerprint(rows):
    """Changes if any piece's ID, title or text does."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(f"{row['id']}\n{as_document(row)}\n".encode())
    return digest.hexdigest()


def shrink(vectors):
    """Each vector as whole numbers from -127 to 127 and one scale: a quarter of the size, with nearly the same scores."""
    matrix = np.stack(list(vectors.values()))
    scales = np.abs(matrix).max(axis=1) / 127
    return np.round(matrix / scales[:, None]).astype(np.int8), scales.astype(np.float32)


def grow(ids, small, scales):
    return dict(zip((str(i) for i in ids), small * scales[:, None], strict=True))


def save_vectors(path, pieces, questions):
    small, scales = shrink(pieces)
    small_questions, question_scales = shrink(questions)
    np.savez_compressed(path, pieces=list(pieces), small=small, scales=scales, questions=list(questions),
                        small_questions=small_questions, question_scales=question_scales)


def load_vectors(path):
    data = np.load(path)
    return (grow(data["pieces"], data["small"], data["scales"]),
            grow(data["questions"], data["small_questions"], data["question_scales"]))


def found(questions, rank, measure, k):
    return sum(measure(k, rank(q), q["article_ids"]) for q in questions)


def best_found(questions, piece_vectors, question_vectors, k):
    index = EmbeddingSearch(piece_vectors)
    return found(questions, lambda q: index.search(question_vectors[q["id"]], k), all_at, k)


def problems(expected, actual):
    """What got worse. The pieces must match exactly, and the counts may only go up."""
    worse = []
    for name, value in actual.items():
        if name.startswith("pieces"):
            if value != expected[name]:
                worse.append(f"{name}: {value}, but the embeddings were made from {expected[name]}")
        elif value < expected[name]:
            worse.append(f"{name}: {value}, down from {expected[name]}")
    return worse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save-vectors", action="store_true", help=f"write {VECTORS.name} from data/embeddings/")
    args = parser.parse_args()
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    best = read_config("best")
    config, top = read_config(best["embeddings_from"]), best["articles"]
    questions = [q for q in read_jsonl(EVAL / "sets" / "tune.jsonl") if q["answerable"]]
    full = saved(store(config)), saved(question_store(config))

    if args.save_vectors:
        if not all(full):
            sys.exit("no embeddings in data/embeddings/: run eval/embeddings.py --run and eval/own_search.py --run first")
        if full[0].keys() != {row["id"] for row in all_pieces(config["piece_words"])}:
            sys.exit("the embeddings aren't of today's article pieces: run eval/embeddings.py")
        wanted = {q["id"] for q in questions}
        save_vectors(VECTORS, full[0], {i: vector for i, vector in full[1].items() if i in wanted})
        print(f"{VECTORS.name}: {VECTORS.stat().st_size / 1e6:.1f} MB")
        before, after = (best_found(questions, *vectors, top) for vectors in (full, load_vectors(VECTORS)))
        print(f"every needed article in the top {top}: {after} of {len(questions)}, and {before} at full size")
        return

    rows = all_pieces(config["piece_words"])
    index = KeywordSearch(read_jsonl(CORPUS))
    actual = {
        "pieces": len(rows),
        "pieces sha256": fingerprint(rows),
        "keyword search, every needed article in the top 10": found(
            questions, lambda q: index.search(q["question"], 10), all_at, 10),
        "keyword search, a needed article in the top 10": found(
            questions, lambda q: index.search(q["question"], 10), hit_at, 10),
    }
    vectors = full if all(full) else load_vectors(VECTORS) if VECTORS.exists() else None
    if vectors:
        actual[BEST] = best_found(questions, *vectors, top)
    for name, value in actual.items():
        print(f"{name}: {value} (expected {expected[name]})")
    if not vectors:
        print(f"SKIPPED {BEST}: no embeddings here. Run this with --save-vectors where they are, and commit {VECTORS.name}")
    if worse := problems(expected, actual):
        sys.exit("\n".join(["", "Search got worse:", *worse]))
    print("nothing got worse")


if __name__ == "__main__":
    main()
