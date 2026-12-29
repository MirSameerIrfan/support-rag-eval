import numpy as np
import own_answer
import pytest
from embeddings import read_config
from google.genai import types
from own_answer import Pipeline, cited, most_usd, prompt, source_text

CONFIG = {"long_article_words": 12, "long_article_pieces": 2}
SHORT = "<html><body><h1>Refunds</h1><p>Cancel within 14 days.</p></body></html>"
LONG = "<html><body><h1>Domains</h1><p>" + " ".join(["word"] * 20) + "</p></body></html>"


def test_the_most_an_answer_can_cost_covers_the_longest_articles_and_every_output_token():
    config = {"writer": "gemini-3.5-flash", "articles": 8, "long_article_words": 1200}
    # 8 x 1,200 words x 1.6 tokens at $1.50 a million, and 8,192 tokens at $9
    assert most_usd(config, 8192) == pytest.approx(0.02304 + 0.073728)


def test_citations_map_numbers_to_articles_in_order_of_first_use():
    ids = ["a", "b", "c"]
    assert cited("Do this [2]. Then that [1, 3]. Again [2].", ids) == ["b", "a", "c"]


def test_citations_outside_the_list_are_ignored():
    assert cited("See [0] and [4] and [1].", ["a", "b"]) == ["a"]


def test_a_short_article_is_given_whole():
    assert source_text(SHORT, ["Cancel within 14 days."], [0.5], CONFIG) == "Refunds\nCancel within 14 days."


def test_a_long_article_is_given_as_its_best_pieces_in_their_original_order():
    pieces, scores = ["first", "second", "third"], [0.9, 0.1, 0.8]
    assert source_text(LONG, pieces, scores, CONFIG) == "Domains\n… first\n… third"


def test_the_prompt_numbers_the_articles_and_ends_with_the_question():
    text = prompt("How do I get a refund?", ["Refunds\nCancel.", "Domains\nConnect."])
    assert text.index("[1] Refunds") < text.index("[2] Domains") < text.index("How do I get a refund?")


def test_a_prompt_without_a_conversation_is_the_one_best_was_tested_with():
    expected = "## Help articles\n\n[1] Refunds\nCancel.\n\n## Customer's question\n\nHow do I get a refund?"
    assert prompt("How do I get a refund?", ["Refunds\nCancel."]) == expected


def test_a_config_can_turn_the_writers_thinking_down_and_best_keeps_the_default():
    assert own_answer.thinking({"thinking_level": "low"}).thinking_level == types.ThinkingLevel.LOW
    assert own_answer.thinking(read_config("best")) is None
    sent = types.GenerateContentConfig(thinking_config=own_answer.thinking(read_config("best")))
    assert "thinking_config" not in sent.model_dump(exclude_none=True)


@pytest.fixture
def search(monkeypatch):
    """A search over three pieces of two articles, without the real embeddings or articles."""
    monkeypatch.setattr(own_answer, "read_config", lambda name: {"piece_words": 350})
    monkeypatch.setattr(own_answer, "store", lambda config: None)
    monkeypatch.setattr(own_answer, "saved", lambda path: {i: np.ones(3) for i in ("a1:0", "a1:1", "b2:0")})
    monkeypatch.setattr(own_answer, "all_pieces", lambda words: pytest.fail("split the articles"))


def test_the_pipeline_uses_the_pieces_it_is_given(search):
    pieces = {"a1:0": "Open Settings.", "a1:1": "Click Save.", "b2:0": "Cancel within 14 days."}
    pipeline = Pipeline({"embeddings_from": "hybrid"}, pieces=pieces)
    assert pipeline.pieces == pieces
    assert pipeline.rows == {"a1": [0, 1], "b2": [2]}


def test_the_most_an_answer_can_cost_includes_the_conversation_and_its_rewrite(search):
    pieces = {"a1:0": "Open Settings.", "a1:1": "Click Save.", "b2:0": "Cancel within 14 days."}
    config = {"embeddings_from": "hybrid", "writer": "gemini-3.5-flash", "articles": 8, "long_article_words": 1200}
    alone = Pipeline(config, max_output_tokens=8192, pieces=pieces)
    follow_ups = {"model": "gemini-3.5-flash", "instructions": "x" * 1000, "max_output_tokens": 300}
    chat = Pipeline(config, max_output_tokens=8192, pieces=pieces, follow_ups=follow_ups, max_history_bytes=5000)
    rewrite = (8000 * 1.50 + 300 * 9.00) / 1e6  # instructions, conversation and the longest question, in bytes
    assert alone.max_rewrite_usd == 0
    assert chat.max_rewrite_usd == pytest.approx(rewrite)
    assert chat.max_usd == pytest.approx(alone.max_usd + 5000 * 1.50 / 1e6 + rewrite)


def test_the_pipeline_wont_start_if_a_searchable_piece_has_no_text(search):
    with pytest.raises(ValueError, match="1 searchable pieces have no text, such as a1:1"):
        Pipeline({"embeddings_from": "hybrid"}, pieces={"a1:0": "Open Settings.", "b2:0": "Cancel within 14 days."})
