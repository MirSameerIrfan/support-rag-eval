import json
from itertools import chain

import embeddings
from embeddings import all_pieces, article_pieces, as_document, batches, save_pieces

PAGE = "<html><body><h1>Refunds</h1><p>{}</p><ul><li>{}</li></ul></body></html>"


def test_a_short_article_is_one_piece_without_its_title():
    title, pieces = article_pieces(PAGE.format("Cancel within 14 days.", "Domains have no guarantee."), 350)
    assert title == "Refunds"
    assert pieces == ["Cancel within 14 days. Domains have no guarantee."]


def test_long_articles_split_between_paragraphs_and_keep_every_word():
    first, second = " ".join(["a"] * 6), " ".join(["b"] * 6)
    _, pieces = article_pieces(PAGE.format(first, second), 10)
    assert pieces == [first, second]


def test_a_paragraph_longer_than_a_piece_is_cut():
    _, pieces = article_pieces(PAGE.format(" ".join(["a"] * 25), "b"), 10)
    assert [len(piece.split()) for piece in pieces] == [10, 10, 6]


def test_a_title_with_no_body_is_embedded_as_its_title():
    assert article_pieces("<html><body><h1>Only a title</h1></body></html>", 350) == ("Only a title", ["Only a title"])


def test_documents_use_googles_title_and_text_format():
    assert as_document({"title": "Refunds", "text": "Cancel."}) == "title: Refunds | text: Cancel."


def test_batches_respect_the_count_and_keep_the_order():
    texts = [f"text {n}" for n in range(250)]
    packed = list(batches(texts))
    assert [len(batch) for batch in packed] == [100, 100, 50]
    assert list(chain(*packed)) == texts


def test_saved_pieces_are_the_pieces_split_from_the_articles(tmp_path, monkeypatch):
    monkeypatch.setattr(embeddings, "DATA", tmp_path)
    (tmp_path / "html").mkdir()
    (tmp_path / "html" / "a1.html").write_text(PAGE.format(" ".join(["a"] * 25), "b"), encoding="utf-8")
    (tmp_path / "html" / "b2.html").write_text(PAGE.format("Cancel within 14 days.", "Café"), encoding="utf-8")
    path, count = save_pieces(10)
    assert path == tmp_path / "pieces-10w.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {row["id"]: row["text"] for row in all_pieces(10)}
    assert count == 4  # 10, 10 and the last 5 words with "b", then the whole second article


def test_two_threads_asking_for_the_first_client_at_once_share_one(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    made = []

    class SlowClient:
        def __init__(self, **settings):
            time.sleep(0.05)  # long enough for the other thread to ask too
            made.append(self)

    monkeypatch.setattr(embeddings.genai, "Client", SlowClient)
    embeddings._client.cache_clear()
    start = threading.Barrier(2)

    def ask(_):
        start.wait()
        return embeddings.client()

    try:
        with ThreadPoolExecutor(2) as pool:
            first, second = pool.map(ask, range(2))
        assert first is second
        assert len(made) == 1
    finally:
        embeddings._client.cache_clear()
