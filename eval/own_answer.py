"""Our own pipeline (E7): our embedding search finds the articles, and Gemini writes the answer from them.

    uv run python eval/own_answer.py                    # show how many of the config's tuning questions are left
    uv run python eval/own_answer.py --run 5            # answer 5 of them, to measure the cost (costs money)
    uv run python eval/own_answer.py --run              # answer the rest
    uv run python eval/own_answer.py --judge            # judge the refusals and compare (costs a little)
    uv run python eval/own_answer.py "my question" --config best    # answer one question
    uv run python eval/own_answer.py --config best --set final      # the final test set (Step 4.2)

On the tuning set a config answers its own list of questions and is compared with its compare_with run. On the final
set it answers all 250 once and is compared with baseline_final_1, which run_eval.py makes. --judge judges the
refusals on both sides that haven't been judged yet. --compare-with names another run to compare with instead, such
as Google's tuned setup on the final set (rephrase-off_final_1), and saves to <run>_vs_<other run>.json.

Each answer is logged to eval/runs/<config>_<set>_1.jsonl with a record in the same format as answer.py's, so
compare_runs.py and compare_pairs.py can read it. A stopped run carries on where it left off.
"""

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from functools import partial

import numpy as np
from answer import EVAL, RUNS, unique
from compare_graders import GOOD, log_in_parallel
from compare_runs import MANY, answers, changes, judged, opens_with_gap
from embeddings import (
    TOKENS_PER_WORD,
    all_pieces,
    as_query,
    client,
    embed,
    http_options,
    read_config,
    saved,
    store,
    with_retries,
)
from follow_ups import conversation, most_rewrite_usd, standalone
from google.genai import types
from google.genai.errors import APIError
from graders import HTML, article_text, judge_refusal, source_articles
from metrics import all_at, hit_at, sign_test
from observability import embedding, generation, record_generation, record_search, stage
from own_search import EmbeddingSearch
from prices import PRICES, usage_and_cost
from run_eval import RESULTS, read_jsonl

# For estimates: $0.0244 an answer on 80 tuning questions, rounded up.
USD_PER_ANSWER = 0.025
# What best is compared with on the final set: Google's default setup, run once by run_eval.py.
FINAL_BASELINE = "baseline_final_1"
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


def thinking(config):
    """The writer's thinking level, if the config sets one (minimal, low, medium or high). Otherwise None, and Gemini
    uses its own default, which is medium for gemini-3.5-flash. best doesn't set one, so it runs exactly as tested."""
    level = config.get("thinking_level")
    return types.ThinkingConfig(thinking_level=level.upper()) if level else None


def prompt(question, sources, history=()):
    """What the writer reads. Without history, as in every eval run, it's exactly the prompt best was tested with."""
    articles = "\n\n".join(f"[{n}] {text}" for n, text in enumerate(sources, 1))
    earlier = f"## Earlier in this conversation\n\n{conversation(history)}\n\n" if history else ""
    return f"## Help articles\n\n{articles}\n\n{earlier}## Customer's question\n\n{question}"


def most_usd(config, max_output_tokens):
    """The most one answer can cost: every article at its longest, and every output token allowed.

    The largest prompt in 330 logged answers was 9,122 tokens, against 15,360 here, which leaves plenty of room for the
    instructions and the question.
    """
    price_in, price_out = PRICES[config["writer"]]
    input_tokens = config["articles"] * config["long_article_words"] * TOKENS_PER_WORD
    return (input_tokens * price_in + max_output_tokens * price_out) / 1e6


class BrokenStream(Exception):
    """Gemini stopped partway through an answer. Unlike a call it refuses, what it had written may be billed."""


class Pipeline:
    def __init__(self, config, max_output_tokens=None, timeout_seconds=None, pieces=None, follow_ups=None,
                 max_history_chars=0):
        """The demo sets both limits, so it knows the most an answer can cost and take. Eval runs set neither, which
        keeps best exactly as tested.

        pieces is {piece ID: text}. The demo passes the ones its image saved (app/build_pieces.py); otherwise they're
        split from the articles here, which takes a few seconds.

        follow_ups is the config that rewrites a follow-up question for the search (follow_ups.py). Only the demo has
        conversations, so only the demo passes it, with the most conversation it will ever send.
        """
        self.config = config
        self.max_output_tokens = max_output_tokens
        self.timeout_seconds = timeout_seconds
        self.follow_ups = follow_ups
        self.max_rewrite_usd = most_rewrite_usd(follow_ups, max_history_chars) if follow_ups else 0.0
        self.max_usd = None
        if max_output_tokens:
            # The writer reads the conversation too. One token per character is more than any it will really be.
            history_usd = max_history_chars * PRICES[config["writer"]][0] / 1e6
            self.max_usd = most_usd(config, max_output_tokens) + history_usd + self.max_rewrite_usd
        search_config = read_config(config["embeddings_from"])
        self.search_config = search_config
        self.search = EmbeddingSearch(saved(store(search_config)))
        if pieces is None:
            pieces = {row["id"]: row["text"] for row in all_pieces(search_config["piece_words"])}
        missing = set(self.search.piece_ids) - pieces.keys()
        if missing:
            raise ValueError(f"{len(missing)} searchable pieces have no text, such as {min(missing)}")
        self.pieces = pieces
        self.rows = defaultdict(list)  # article ID -> its rows in the search matrix, in piece order
        for row, piece_id in sorted(enumerate(self.search.piece_ids), key=lambda pair: int(pair[1].split(":")[1])):
            self.rows[piece_id.split(":")[0]].append(row)

    def ask(self, question):
        """One answer. Each stage is a span when the OpenTelemetry SDK is installed (observability.py)."""
        started = time.perf_counter()
        found = self._find(question)
        writer = self.config["writer"]
        writing = time.perf_counter()
        with generation(writer) as span:
            response = with_retries(
                lambda: client().models.generate_content(**self._request(question, found["sources"]))
            )
            tokens, usd = usage_and_cost(response.usage_metadata, writer)
            record_generation(span, response, writer, tokens, usd)
        return self._result(response.text or "", found, question, started, writing, tokens, usd, response.model_version)

    def stream(self, question, history=()):
        """The same answer in parts, for the demo's page. history is the conversation so far, oldest first, as
        [{"question", "answer"}]. Yields:

            {"type": "found", "retrieved_ids", "usd"}    the articles, before anything is written, so a caller that
                                                         stops here never starts the writer. usd is the cost so far
            {"type": "text", "text"}                     the answer as it's written
            {"type": "result", ...}                      what ask() returns, plus seconds_first_text

        A follow-up is rewritten to stand on its own before the search. A first question is searched as it's typed,
        because rephrasing made search worse (E2).
        """
        started = time.perf_counter()
        query, usd = question, 0.0
        if history:
            query, usd = standalone(question, history, self.follow_ups, self.timeout_seconds)
        found = self._find(query)
        yield {"type": "found", "retrieved_ids": found["article_ids"], "usd": usd}

        writer = self.config["writer"]
        request = self._request(question, found["sources"], history)
        writing = time.perf_counter()
        first_text, parts, usage = None, [], None
        with generation(writer) as span:

            def begin():  # nothing is sent until the first part is asked for, so that's what has to be retried
                chunks = iter(client().models.generate_content_stream(**request))
                return next(chunks, None), chunks

            chunk, rest = with_retries(begin)
            while chunk:
                usage = chunk.usage_metadata or usage  # each part's count covers the ones before it
                if chunk.text:
                    first_text = first_text or time.perf_counter() - started
                    parts.append(chunk.text)
                    yield {"type": "text", "text": chunk.text}
                last = chunk
                try:
                    chunk = next(rest, None)
                except APIError as error:
                    raise BrokenStream(str(error)) from error
            if not usage or usage.prompt_token_count is None:
                raise BrokenStream("the answer ended without its token counts")
            tokens, writing_usd = usage_and_cost(usage, writer)
            record_generation(span, last, writer, tokens, writing_usd)
        result = self._result("".join(parts), found, query, started, writing, tokens, usd + writing_usd,
                              last.model_version)
        yield {"type": "result", "seconds_first_text": round(first_text, 2) if first_text else None} | result

    def _find(self, query):
        """The articles for a search query, and what the writer reads from each."""
        started = time.perf_counter()
        sc = self.search_config
        with embedding(sc["embedding_model"]):
            vector = np.asarray(
                embed([as_query(query)], sc["embedding_model"], sc["dimensions"], self.timeout_seconds)[0]
            )
        embedded = time.perf_counter() - started
        with stage("search") as span:
            scores = self.search.matrix @ vector
            article_ids = self.search.rank(scores, self.config["articles"])
            top_score = float(scores.max())
            record_search(span, article_ids, top_score)
        with stage("context") as span:
            sources = [
                source_text(
                    (HTML / f"{i}.html").read_text(encoding="utf-8"),
                    [self.pieces[self.search.piece_ids[row]] for row in self.rows[i]],
                    [float(scores[row]) for row in self.rows[i]],
                    self.config,
                )
                for i in article_ids
            ]
            span.set_attribute("rag.context_words", sum(len(source.split()) for source in sources))
        return {"article_ids": article_ids, "sources": sources, "top_score": top_score, "seconds": embedded}

    def _request(self, question, sources, history=()):
        return {
            "model": self.config["writer"],
            "contents": prompt(question, sources, history),
            "config": types.GenerateContentConfig(
                system_instruction=self.config["instructions"],
                thinking_config=thinking(self.config),
                max_output_tokens=self.max_output_tokens,  # thinking counts towards it
                http_options=http_options(self.timeout_seconds),
            ),
        }

    @staticmethod
    def _result(text, found, query, started, writing, tokens, usd, model_version):
        article_ids = found["article_ids"]
        record = {
            "answer": text,
            "state": "SUCCEEDED" if text else "FAILED",
            "skipped_reasons": [],
            "support_score": None,
            "claims": [],
            "cited_ids": cited(text, article_ids),
            "retrieved_ids": article_ids,
            "titles": {i: source.splitlines()[0] for i, source in zip(article_ids, found["sources"], strict=True)},
            "searches": [query],
        }
        return {
            "seconds": round(time.perf_counter() - started, 2),
            "seconds_embedding": round(found["seconds"], 2),
            "seconds_writing": round(time.perf_counter() - writing, 2),
            "top_score": round(found["top_score"], 4),
            "tokens": tokens,
            "usd": usd,
            # The version Google says answered, which can differ from the writer the config asks for.
            "model_version": model_version,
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


def summarise(questions, run_id, compare_with):
    """Our run against the one it's compared with, over the questions both have answered."""
    ours, theirs = answers(run_id), answers(compare_with)
    asked = [q for q in questions if q["id"] in ours and q["id"] in theirs]
    answerable = [q for q in asked if q["answerable"]]
    unanswerable = [q for q in asked if not q["answerable"]]
    records = {"ours": ours, compare_with: theirs}
    verdicts = {"ours": judged(run_id), compare_with: judged(compare_with)}
    calls = {
        side: {call["question_id"]: call for call in read_jsonl(RUNS / f"{run}.jsonl")}
        for side, run in (("ours", run_id), (compare_with, compare_with))
    }

    def both(count):
        return {side: count(side) for side in records}

    def refused(side, q):
        return verdicts[side].get(q["id"], {}).get("verdict") in GOOD

    def given(side, q):
        return records[side][q["id"]]["retrieved_ids"]

    def cites(side, q):
        return set(records[side][q["id"]]["cited_ids"])

    found = changes(
        *({q["id"]: all_at(MANY, given(side, q), q["article_ids"]) for q in answerable} for side in (compare_with, "ours"))
    )
    refusals = changes(*({q["id"]: refused(side, q) for q in unanswerable} for side in (compare_with, "ours")))
    seconds = {side: [calls[side][q["id"]]["seconds"] for q in asked] for side in records}
    return {
        "questions": len(asked),
        "proper refusals (judge)": both(lambda side: sum(refused(side, q) for q in unanswerable))
        | {
            "questions": len(unanswerable),
            "gained": len(refusals["gained"]),
            "lost": len(refusals["lost"]),
            "sign test p": round(sign_test(len(refusals["gained"]), len(refusals["lost"])), 3),
        },
        "refusals judged": both(lambda side: sum(q["id"] in verdicts[side] for q in unanswerable)),
        "proper refusals by category": {
            category: both(lambda side, c=category: sum(refused(side, q) for q in unanswerable if q["category"] == c))
            | {"questions": sum(q["category"] == category for q in unanswerable)}
            for category in sorted({q["category"] for q in unanswerable})
        },
        "answerable answers opening with a gap": both(
            lambda side: sum(opens_with_gap(records[side][q["id"]]["answer"]) for q in answerable)
        )
        | {"questions": len(answerable)},
        "every needed article given to the writer": {
            "ours": found["after"],
            compare_with: found["before"],
            "questions": len(answerable),
            "gained": len(found["gained"]),
            "lost": len(found["lost"]),
            "sign test p": round(sign_test(len(found["gained"]), len(found["lost"])), 3),
        },
        "any needed article given to the writer": both(
            lambda side: sum(hit_at(MANY, given(side, q), q["article_ids"]) for q in answerable)
        ),
        "answers citing an expected article": both(
            lambda side: sum(bool(cites(side, q) & set(q["article_ids"])) for q in answerable)
        ),
        "answers citing nothing": both(lambda side: sum(not cites(side, q) for q in answerable)),
        "model versions that answered": dict(
            Counter(calls["ours"][q["id"]].get("model_version") or "not recorded" for q in asked)
        ),
        "usd per answer": round(statistics.mean(calls["ours"][q["id"]]["usd"] for q in asked), 5),
        "tokens per answer": {
            key: round(statistics.mean(calls["ours"][q["id"]]["tokens"][key] for q in asked))
            for key in ("input", "output", "thinking")
        },
        "seconds p50, p95": {side: [percentile(seconds[side], 50), percentile(seconds[side], 95)] for side in records},
        "seconds embedding the question, p50": percentile(
            [calls["ours"][q["id"]]["seconds_embedding"] for q in asked], 50
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--config", default="embedding-answer")
    parser.add_argument("--run", nargs="?", const=0, type=int, metavar="QUESTIONS",
                        help="answer the missing questions (costs money); give a number to answer only that many")
    parser.add_argument("--set", default="tune", choices=["tune", "final"],
                        help="tune: the config's own questions; final: the whole final test set, once (Step 4.2)")
    parser.add_argument("--judge", action="store_true", help="judge the refusals not judged yet (costs a little)")
    parser.add_argument("--compare-with", metavar="RUN",
                        help="compare with another run of the same questions, such as rephrase-off_final_1")
    args = parser.parse_args()
    config = read_config(args.config)
    pipeline = Pipeline(config)

    if args.question:
        result = pipeline.ask(args.question)
        print(result["record"]["answer"], "\n")
        for i in result["record"]["retrieved_ids"]:
            print(("cited  " if i in result["record"]["cited_ids"] else "       ") + result["record"]["titles"][i])
        print(f"\n{result['seconds']} s, ${result['usd']:.4f}, tokens {result['tokens']}, by {result['model_version']}")
        return

    run_id = f"{args.config}_{args.set}_1"
    questions = read_jsonl(EVAL / "sets" / f"{args.set}.jsonl")
    if args.set == "tune":
        if "questions" not in config:
            sys.exit(f"{args.config} lists no tuning questions: ask it one question, or use --set final")
        by_id = {q["id"]: q for q in questions}
        questions = [by_id[i] for i in config["questions"]]
    usual = config["compare_with"] if args.set == "tune" else FINAL_BASELINE
    compare_with = args.compare_with or usual
    done = answers(run_id)
    missing = [q for q in questions if q["id"] not in done]
    print(f"{run_id}: {len(questions) - len(missing)} of {len(questions)} answered, {len(missing)} left")
    if missing and args.run is None:
        print(f"about ${len(missing) * USD_PER_ANSWER:.2f} to answer them; add --run to start")
    if missing and args.run is not None:
        answer_missing(pipeline, missing[: args.run or None], run_id, args.config)

    if args.judge:
        for judged_run in (run_id, compare_with):
            verdicts, records = judged(judged_run), answers(judged_run)
            jobs = {
                q["id"]: partial(
                    judge_refusal, q, source_articles(q, records[q["id"]]["cited_ids"]), records[q["id"]]["answer"]
                )
                for q in questions
                if not q["answerable"] and q["id"] in records and q["id"] not in verdicts
            }
            if jobs:
                print(f"judging {len(jobs)} refusals in {judged_run}")
                log_in_parallel(jobs, RUNS / f"judged_{judged_run}.jsonl")

    if not answers(run_id):
        return
    if not answers(compare_with):
        print(f"{compare_with} hasn't run yet, so there's nothing to compare with")
        return
    result = summarise(questions, run_id, compare_with)
    name = run_id if compare_with == usual else f"{run_id}_vs_{compare_with}"
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
