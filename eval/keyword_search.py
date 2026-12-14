"""Plain keyword search (BM25) over the articles: the simple method Google's search has to beat.

    uv run python eval/keyword_search.py                        # score it on the tuning set, for free
    uv run python eval/keyword_search.py "connect my domain"    # show the best matches

It runs on this machine with no model. It will become one half of our own search pipeline (experiment E7).
"""

import argparse
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from answer import EVAL
from metrics import all_at, hit_at
from run_eval import read_jsonl

CORPUS = Path(__file__).parents[1] / "data" / "wixqa" / "wix_kb_corpus.jsonl"
K1 = 1.2  # how quickly repeating a word stops helping
B = 0.75  # how strongly long articles are marked down
TITLE_WEIGHT = 3  # a word in the title counts this many times
STOP_WORDS = set(
    "a an the i my is it to of in on for and or so how do does can we you your me with from that this what when are be "  # noqa: SIM905
    "at by as if they them their have has was were will would which who why where there one also get make all its than "
    "then about not no".split()
)


def words(text):
    """Lower case, without common words or simple endings, so "connecting domains" matches "connect domain"."""
    found = (word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP_WORDS)
    return [re.sub(r"(ing|ies|es|s|ed)$", "", word) if len(word) > 4 else word for word in found]


class KeywordSearch:
    def __init__(self, articles):
        self.ids = [article["id"] for article in articles]
        counts = [Counter(words((article["title"] + " ") * TITLE_WEIGHT + article["contents"])) for article in articles]
        lengths = [count.total() for count in counts]
        average = statistics.mean(lengths)
        self.length_factor = [K1 * (1 - B + B * length / average) for length in lengths]
        self.articles_with = defaultdict(list)
        for number, count in enumerate(counts):
            for word, times in count.items():
                self.articles_with[word].append((number, times))

    def search(self, question, limit=10):
        scores = defaultdict(float)
        for word in set(words(question)):
            matches = self.articles_with.get(word, [])
            rarity = math.log(1 + (len(self.ids) - len(matches) + 0.5) / (len(matches) + 0.5))
            for number, times in matches:
                scores[number] += rarity * times * (K1 + 1) / (times + self.length_factor[number])
        best = sorted(scores, key=lambda number: -scores[number])[:limit]
        return [self.ids[number] for number in best]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()
    articles = read_jsonl(CORPUS)
    index = KeywordSearch(articles)
    if args.question:
        titles = {article["id"]: article["title"] for article in articles}
        print("\n".join(titles[i] for i in index.search(args.question)))
        return
    questions = [question for question in read_jsonl(EVAL / "sets" / "tune.jsonl") if question["answerable"]]
    found = [(index.search(question["question"]), question["article_ids"]) for question in questions]
    for k in (5, 10):
        print(f"hit@{k} {statistics.mean(hit_at(k, *pair) for pair in found):.3f}")
        print(f"all@{k} {statistics.mean(all_at(k, *pair) for pair in found):.3f}")


if __name__ == "__main__":
    main()
