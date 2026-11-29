"""Bootstrap CIs: plain, cluster (by article) and paired."""

from collections import Counter

import numpy as np
import pytest

from vericite.eval.calibration import ece
from vericite.eval.cls_metrics import catch_rate, macro_f1
from vericite.eval.retrieval_metrics import recall_at_k
from vericite.eval.stats import bootstrap_ci, paired_bootstrap, resample_indices


def mean(x):
    return float(np.mean(x))


def test_constant_data_gives_degenerate_ci():
    ci = bootstrap_ci(mean, [1.0, 1.0, 1.0], n_resamples=200)
    assert (ci.estimate, ci.lo, ci.hi, ci.n_nan) == (1.0, 1.0, 1.0, 0)


def test_seeded_and_reproducible():
    x = np.random.default_rng(3).random(50)
    assert bootstrap_ci(mean, x, seed=7) == bootstrap_ci(mean, x, seed=7)
    assert bootstrap_ci(mean, x, seed=7) != bootstrap_ci(mean, x, seed=8)


def test_width_matches_normal_approximation():
    x = np.array([0, 1] * 200, dtype=float)  # p = 0.5, n = 400, SE = 0.025
    ci = bootstrap_ci(mean, x, n_resamples=2000)
    assert ci.lo < 0.5 < ci.hi
    assert ci.hi - ci.lo == pytest.approx(2 * 1.96 * 0.025, rel=0.15)


def test_works_with_label_and_ragged_inputs():
    t = ["ACCURATE", "NOT_ACCURATE", "IRRELEVANT"] * 10
    p = ["ACCURATE", "NOT_ACCURATE", "ACCURATE"] * 10
    ci = bootstrap_ci(macro_f1, t, p, n_resamples=100)
    assert ci.lo <= ci.estimate <= ci.hi
    retrieved = [["a", "b"], ["c"], ["d", "e"]] * 5
    gold = [{"b"}, {"x"}, {"d"}] * 5
    ci = bootstrap_ci(lambda r, g: recall_at_k(r, g, 2), retrieved, gold, n_resamples=100)
    assert ci.estimate == pytest.approx(2 / 3)


def test_nan_resamples_are_counted():
    t = ["NOT_ACCURATE"] + ["ACCURATE"] * 9
    p = ["NOT_ACCURATE"] + ["ACCURATE"] * 9
    ci = bootstrap_ci(catch_rate, t, p, n_resamples=500)
    assert ci.n_nan > 0  # resamples that drew no NOT_ACCURATE citation
    assert ci.lo == ci.hi == 1.0


def test_cluster_resamples_keep_whole_clusters():
    clusters = ["a", "a", "a", "b", "c", "c"]
    rng = np.random.default_rng(0)
    for idx in resample_indices(6, 50, rng, clusters):
        c = Counter(idx.tolist())
        assert c[0] == c[1] == c[2]  # cluster a drawn as a whole
        assert c[4] == c[5]
        assert sum(c[i] for i in (0, 3, 4)) == 3  # three cluster draws per resample


def test_cluster_bootstrap_is_wider_for_correlated_data():
    rng = np.random.default_rng(1)
    cluster_values = rng.integers(0, 2, size=12).astype(float)
    x = np.repeat(cluster_values, 25)  # citations to one article share their outcome
    clusters = np.repeat(np.arange(12), 25)
    iid = bootstrap_ci(mean, x)
    clu = bootstrap_ci(mean, x, clusters=clusters)
    assert clu.estimate == iid.estimate
    assert (clu.hi - clu.lo) > 2 * (iid.hi - iid.lo)


def test_paired_bootstrap_identical_systems():
    y = np.array([1, 0, 1, 1, 0], dtype=float)
    r = paired_bootstrap(mean, (y,), (y,), n_resamples=200)
    assert (r.diff, r.lo, r.hi) == (0.0, 0.0, 0.0)
    assert not r.excludes_zero


def test_paired_bootstrap_detects_a_clear_difference():
    a = np.ones(60)
    b = np.array([1, 0] * 30, dtype=float)
    r = paired_bootstrap(mean, (a,), (b,))
    assert r.estimate_a == 1.0 and r.estimate_b == 0.5 and r.diff == 0.5
    assert r.excludes_zero and r.lo > 0 and r.share_diff_positive == 1.0
    assert r.as_dict()["excludes_zero"] is True


def test_paired_bootstrap_ece_two_confidence_sources():
    # E4-style: same citations, verbal confidence vs vote share, lower ECE is better.
    rng = np.random.default_rng(2)
    correct = (rng.random(300) < 0.7).astype(float)
    vote = np.full(300, 0.7)  # perfectly calibrated on average
    verbal = np.full(300, 0.95)  # overconfident
    r = paired_bootstrap(lambda c, y: ece(c, y, 10), (verbal, correct), (vote, correct))
    assert r.diff > 0.15 and r.excludes_zero


def test_paired_requires_equal_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap(mean, ([1.0, 2.0],), ([1.0],))
    with pytest.raises(ValueError):
        bootstrap_ci(mean, [1.0], clusters=["a", "b"])
