"""E7: turn the articles into embeddings with Google's model, for our own search pipeline.

    uv run python eval/embeddings.py              # count the pieces and tokens, and show the cost (free)
    uv run python eval/embeddings.py --run 20     # embed the first 20 articles (costs money)
    uv run python eval/embeddings.py --run        # embed the rest

An embedding is a list of numbers that captures what a text means, so texts about the same thing get similar lists.
The model runs on Vertex AI. Vectors are saved to data/embeddings/ as they arrive, so a stopped run carries on.
"""

import argparse
import base64
import functools
import json
import threading
import time
from pathlib import Path

import numpy as np
import yaml
from answer import EVAL
from bs4 import BeautifulSoup
from google import genai
from google.api_core.exceptions import GoogleAPIError
from google.genai import types
from google.genai.errors import APIError
from graders import PROJECT
from observability import note_retry

DATA = Path(__file__).parents[1] / "data"
EMBEDDINGS = DATA / "embeddings"
PRICE_PER_MILLION_TOKENS = 0.20  # gemini-embedding-2, online text input
MAX_TEXTS = 100  # per request
MAX_TOKENS = 15_000  # per request, estimated, under the documented 20,000
TOKENS_PER_WORD = 1.6  # a generous guess for packing requests; the cost uses Google's own count


def read_config(name="hybrid"):
    return yaml.safe_load((EVAL / "search_configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def article_pieces(html, max_words):
    """Split an article's text into pieces of at most max_words, keeping paragraphs and list items whole where it can.

    Returns (title, pieces). The title isn't repeated in the pieces, because each piece is embedded with it.
    """
    soup = BeautifulSoup(html, "html.parser")
    title = soup.h1.get_text(" ", strip=True)
    soup.h1.decompose()
    lines = [" ".join(line.split()) for line in soup.body.get_text("\n").splitlines()]
    pieces, current = [], []
    for line in filter(None, lines):
        words = line.split()
        while len(words) > max_words:  # a paragraph too long for one piece
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces.append(" ".join(words[:max_words]))
            words = words[max_words:]
        if len(current) + len(words) > max_words:
            pieces.append(" ".join(current))
            current = []
        current += words
    if current or not pieces:
        pieces.append(" ".join(current) or title)  # a title with no body is embedded as its title
    return title, pieces


def all_pieces(max_words):
    """Every piece of every article, in a fixed order, with an ID like '<article id>:0'."""
    rows = []
    for path in sorted((DATA / "html").glob("*.html")):
        title, pieces = article_pieces(path.read_text(encoding="utf-8"), max_words)
        rows += [{"id": f"{path.stem}:{n}", "article_id": path.stem, "title": title, "text": text}
                 for n, text in enumerate(pieces)]
    return rows


def pieces_file(max_words):
    return DATA / f"pieces-{max_words}w.json"


def save_pieces(max_words):
    """Write {piece ID: text} for every piece to one file, so the demo can start without parsing 6,221 HTML files."""
    pieces = {row["id"]: row["text"] for row in all_pieces(max_words)}
    path = pieces_file(max_words)
    path.write_text(json.dumps(pieces, ensure_ascii=False), encoding="utf-8")
    return path, len(pieces)


def as_document(piece):
    """The model has no task setting. Google's format for a searchable text is a title and text prefix."""
    return f"title: {piece['title']} | text: {piece['text']}"


def as_query(question):
    return f"task: search result | query: {question}"


def batches(texts):
    """Pack texts into requests by count and estimated tokens."""
    batch, tokens = [], 0
    for text in texts:
        size = len(text.split()) * TOKENS_PER_WORD
        if batch and (len(batch) == MAX_TEXTS or tokens + size > MAX_TOKENS):
            yield batch
            batch, tokens = [], 0
        batch.append(text)
        tokens += size
    if batch:
        yield batch


@functools.cache
def _client():
    return genai.Client(vertexai=True, project=PROJECT, location="global")


_CLIENT_LOCK = threading.Lock()


def client():
    """One client for the whole process. Without the lock, two threads asking for the first one at the same moment each
    make one, and the one the cache doesn't keep is thrown away mid-request, which closes its connection ("Cannot send a
    request, as the client has been closed"). The demo's safety check and search start together, so its first question
    after every start did that."""
    with _CLIENT_LOCK:
        return _client()


def with_retries(call, attempts=5):
    for attempt in range(attempts):
        try:
            return call()
        except (APIError, GoogleAPIError) as error:
            code = getattr(error, "code", 500)
            if attempt == attempts - 1 or code not in (429, 500, 503):
                raise
            note_retry(error, code, attempt + 1, 2**attempt * 5)
            time.sleep(2**attempt * 5)


def count_tokens(texts, model):
    """Google's own count, which is free. The response to an embedding request doesn't report it."""
    return sum(
        with_retries(lambda batch=batch: client().models.count_tokens(model=model, contents=batch)).total_tokens
        for batch in batches(texts)
    )


def http_options(timeout_seconds):
    """How long to wait for one Gemini call. None leaves the client's own settings alone."""
    return types.HttpOptions(timeout=timeout_seconds * 1000) if timeout_seconds else None


def embed(texts, model, dimensions, timeout_seconds=None):
    """One vector per text. Each text goes in its own Content: a plain list of strings gets one combined vector."""
    contents = [types.Content(parts=[types.Part(text=text)]) for text in texts]
    config = types.EmbedContentConfig(output_dimensionality=dimensions, http_options=http_options(timeout_seconds))
    response = with_retries(lambda: client().models.embed_content(model=model, contents=contents, config=config))
    if len(response.embeddings) != len(texts):
        raise RuntimeError(f"asked for {len(texts)} embeddings and got {len(response.embeddings)}")
    return [embedding.values for embedding in response.embeddings]


def store(config):
    return EMBEDDINGS / f"{config['embedding_model']}-{config['dimensions']}-{config['piece_words']}w.jsonl"


def pack(vector):
    return base64.b64encode(np.asarray(vector, dtype=np.float32).tobytes()).decode()


def unpack(text):
    return np.frombuffer(base64.b64decode(text), dtype=np.float32)


def saved(path):
    """{id: vector} for every line saved so far."""
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    return {row["id"]: unpack(row["vector"]) for row in rows}


def embed_missing(rows, texts, path, config):
    """Embed the rows not saved yet, appending each request's vectors as they arrive."""
    done = saved(path)
    todo = [(row, text) for row, text in zip(rows, texts, strict=True) if row["id"] not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    finished = 0
    for batch in batches([text for _, text in todo]):
        part = todo[finished : finished + len(batch)]
        vectors = embed(batch, config["embedding_model"], config["dimensions"])
        with path.open("a", encoding="utf-8") as file:
            for (row, _), vector in zip(part, vectors, strict=True):
                file.write(json.dumps({"id": row["id"], "vector": pack(vector)}) + "\n")
        finished += len(batch)
        print(f"  {finished} of {len(todo)} embedded", end="\r")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="hybrid")
    parser.add_argument("--run", nargs="?", const=0, type=int, metavar="ARTICLES",
                        help="embed the missing pieces (costs money); give a number to embed only that many articles")
    args = parser.parse_args()
    config = read_config(args.config)
    rows = all_pieces(config["piece_words"])
    if args.run:
        first = sorted({row["article_id"] for row in rows})[: args.run]
        rows = [row for row in rows if row["article_id"] in first]
    path = store(config)
    done = saved(path)
    todo = [row for row in rows if row["id"] not in done]
    articles = len({row["article_id"] for row in rows})
    print(f"{articles} articles in {len(rows)} pieces, {len(todo)} pieces still to embed")
    texts = [as_document(row) for row in todo]
    if not texts:
        return
    tokens = count_tokens(texts, config["embedding_model"])
    print(f"{tokens:,} tokens, ${tokens / 1e6 * PRICE_PER_MILLION_TOKENS:.2f} at list price")
    if args.run is not None:
        embed_missing(todo, texts, path, config)
        print(f"saved to {path.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
