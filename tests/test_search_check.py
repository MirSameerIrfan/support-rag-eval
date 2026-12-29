import json

import numpy as np
import pytest
import search_check
from search_check import best_found, fingerprint, load_vectors, problems, save_vectors


def test_the_expected_numbers_are_the_ones_in_the_saved_results():
    expected = json.loads(search_check.EXPECTED.read_text())
    results = search_check.EVAL / "results"
    search = json.loads((results / "own-search-hybrid_tune.json").read_text())["summary"]
    rerank = json.loads((results / "rerank_tune_1.json").read_text())
    assert expected["keyword search, every needed article in the top 10"] == (
        search["every needed article in the top 10"]["keyword"])
    assert expected["keyword search, a needed article in the top 10"] == search["a needed article in the top 10"]["keyword"]
    assert expected[search_check.BEST] == rerank["every needed article"]["embedding"]["8"]


def test_any_change_to_a_piece_changes_the_fingerprint():
    row = {"id": "a:0", "title": "Refunds", "text": "Cancel within 14 days."}
    assert fingerprint([row]) == fingerprint([dict(row)])
    assert len({fingerprint([row | change]) for change in ({}, {"id": "a:1"}, {"title": "Refund"}, {"text": "Cancel."})}) == 4


def test_fewer_found_or_different_pieces_is_a_problem_and_more_found_is_not():
    expected = {"pieces": 10, "pieces sha256": "abc", "keyword": 113}
    assert problems(expected, expected) == []
    assert problems(expected, expected | {"keyword": 120}) == []
    assert problems(expected, expected | {"keyword": 112}) == ["keyword: 112, down from 113"]
    assert len(problems(expected, {"pieces": 11, "pieces sha256": "abd", "keyword": 1})) == 3


@pytest.mark.parametrize("scale", [1.0, 7.5])
def test_the_small_copy_ranks_like_the_full_vectors(tmp_path, scale):
    rng = np.random.default_rng(0)
    pieces = {f"a{n}:0": rng.normal(size=64).astype(np.float32) * scale for n in range(300)}
    # Each question is close to one article, as a real one is
    questions = {f"q{n}": pieces[f"a{n}:0"] + rng.normal(size=64).astype(np.float32) * 0.3 * scale for n in range(50)}
    rows = [{"id": f"q{n}", "article_ids": [f"a{n}"]} for n in range(50)]
    save_vectors(tmp_path / "v.npz", pieces, questions)
    small = load_vectors(tmp_path / "v.npz")
    assert list(small[0]) == list(pieces)
    assert np.allclose(np.stack(list(small[0].values())), np.stack(list(pieces.values())), atol=0.02 * scale)
    assert best_found(rows, *small, 1) == best_found(rows, pieces, questions, 1) == 50
