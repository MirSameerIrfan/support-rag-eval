from keyword_search import KeywordSearch, words

ARTICLES = [
    {"id": "domain", "title": "Connecting a Domain", "contents": "Connect a domain you own to your site."},
    {"id": "refund", "title": "Refunds", "contents": "Request a refund for your plan or your domain."},
    {"id": "blog", "title": "Wix Blog", "contents": "Write a post."},
]


def test_words_match_across_simple_endings():
    assert words("Connecting the domains") == words("connect domain")


def test_best_match_comes_first_and_unrelated_articles_are_left_out():
    assert KeywordSearch(ARTICLES).search("how do I connect my domain") == ["domain", "refund"]


def test_a_question_with_no_matching_words_finds_nothing():
    assert KeywordSearch(ARTICLES).search("the xylophone") == []
