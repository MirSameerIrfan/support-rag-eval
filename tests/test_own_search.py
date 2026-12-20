import numpy as np
import pytest
from metrics import sign_test
from own_search import EmbeddingSearch, fuse


def test_fusion_lifts_an_article_both_methods_rank_well():
    assert fuse([["a", "b", "c"], ["b", "d", "a"]]) == ["b", "a", "d", "c"]


def test_fusion_keeps_an_article_only_one_method_found():
    assert set(fuse([["a"], ["b"]])) == {"a", "b"}


def test_an_article_ranks_by_its_best_piece_and_appears_once():
    vectors = {"long:0": np.array([0.0, 1.0]), "long:1": np.array([1.0, 0.0]), "short:0": np.array([0.6, 0.8])}
    assert EmbeddingSearch(vectors).search(np.array([1.0, 0.0])) == ["long", "short"]


@pytest.mark.parametrize(("gained", "lost", "p"), [(19, 7, 0.029), (18, 10, 0.185), (0, 0, 1.0), (5, 5, 1.0)])
def test_sign_test_matches_the_values_used_so_far(gained, lost, p):
    assert sign_test(gained, lost) == pytest.approx(p, abs=0.001)
