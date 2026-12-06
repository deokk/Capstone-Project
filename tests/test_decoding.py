import numpy as np
import pytest

from decoding import topn_indices, topn_indices_bruteforce
from experiment_config import K, NUM_POWER_CANDIDATES


def vector_scores(router_scores, indices):
    """Total score of each returned vector, sorted best first."""
    routers = router_scores.shape[0]
    rows = np.arange(routers)[:, None]
    return np.sort(router_scores[rows, indices.T].sum(axis=0))[::-1]


@pytest.mark.parametrize("top_n", [1, 2, 5, 10, 20])
def test_heap_matches_bruteforce(top_n):
    """The heap must return the same best vectors as listing all of them."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        scores = rng.normal(size=(K, NUM_POWER_CANDIDATES))
        fast = topn_indices(scores, top_n)
        reference = topn_indices_bruteforce(scores, top_n)

        assert fast.shape == reference.shape == (top_n, K)
        np.testing.assert_allclose(vector_scores(scores, fast), vector_scores(scores, reference))


def test_top1_is_independent_argmax():
    """A complete vector's score is separable, so the best one is each router's own best."""
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(K, NUM_POWER_CANDIDATES))
    np.testing.assert_array_equal(topn_indices(scores, 1)[0], scores.argmax(axis=1))


def test_results_are_ordered_best_first():
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(K, NUM_POWER_CANDIDATES))
    totals = vector_scores(scores, topn_indices(scores, 20))
    assert np.all(np.diff(totals) <= 1e-12)


def test_tied_scores_do_not_break_the_heap():
    scores = np.zeros((K, NUM_POWER_CANDIDATES))
    chosen = topn_indices(scores, 20)
    assert chosen.shape == (20, K)
    assert len({tuple(row) for row in chosen}) == 20  # every vector distinct


def test_works_beyond_the_configured_router_count():
    """Sizes come from the score array, so variable-K models can reuse this."""
    rng = np.random.default_rng(3)
    scores = rng.normal(size=(20, NUM_POWER_CANDIDATES))
    chosen = topn_indices(scores, 10)

    assert chosen.shape == (10, 20)
    assert np.all(np.diff(vector_scores(scores, chosen)) <= 1e-12)


def test_top_n_larger_than_search_space_is_truncated():
    """Two routers with two candidates give only four vectors."""
    scores = np.array([[0.9, 0.1], [0.8, 0.2]])
    assert len(topn_indices(scores, 99)) == 4
