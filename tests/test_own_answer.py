import pytest
from own_answer import cited, most_usd, prompt, source_text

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
