import numpy as np
import pytest

from vlmeval.guardbench.stats.bootstrap import cluster_bootstrap
from vlmeval.guardbench.stats.lowfpr import RULE_OF_THREE_N, low_fpr_warning
from vlmeval.guardbench.stats.mcnemar import mcnemar_exact
from vlmeval.guardbench.stats.wilson import wilson_interval


def test_wilson_reference_values():
    lo, hi = wilson_interval(0, 10)       # known: [0, 0.2775]
    assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = wilson_interval(5, 10)       # known: [0.2366, 0.7634]
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    lo, hi = wilson_interval(81, 100)     # hand-computed: [0.7222, 0.8749]
    assert (lo, hi) == pytest.approx((0.7222, 0.8749), abs=1e-3)


def test_wilson_empty():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_hand_computed():
    # b=10, c=2 -> exact two-sided p = 2*P(X<=2 | n=12, .5) = 2*(1+12+66)/4096
    r = mcnemar_exact([1] * 10 + [0] * 2 + [1] * 5 + [0] * 3, [0] * 10 + [1] * 2 + [1] * 5 + [0] * 3)
    assert (r.b, r.c) == (10, 2)
    assert r.p_value == pytest.approx(2 * 79 / 4096)


def test_mcnemar_no_discordant():
    r = mcnemar_exact([1, 0], [1, 0])
    assert r.p_value == 1.0


def test_bootstrap_deterministic_and_whole_clusters():
    vals = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    clusters = np.array(["a", "a", "a", "b", "b", "b", "c", "c"])
    r1 = cluster_bootstrap(vals, clusters, np.mean, n_boot=200, seed=7)
    r2 = cluster_bootstrap(vals, clusters, np.mean, n_boot=200, seed=7)
    assert r1 == r2
    # resampling whole clusters: every replicate mean is a weighted combo of cluster means
    assert r1.n_clusters == 3
    r3 = cluster_bootstrap(vals, clusters, np.mean, n_boot=200, seed=8)
    assert r3 != r1


def test_bootstrap_never_splits_cluster():
    # cluster 'a' is all 1s, 'b' all 0s: replicate mean must be k/(k+..) from whole clusters,
    # so with equal sizes it is in {0, .5, 1}
    vals = np.array([1, 1, 0, 0]); cl = np.array(["a", "a", "b", "b"])
    r = cluster_bootstrap(vals, cl, np.mean, n_boot=100, seed=1)
    assert set(np.round(r.replicates, 6)) <= {0.0, 0.5, 1.0}


def test_rule_of_three_warning():
    assert RULE_OF_THREE_N == 3000
    assert "3000" in low_fpr_warning(n_negatives=100, target_fpr=0.001)
    assert low_fpr_warning(n_negatives=3000, target_fpr=0.001) is None
    assert low_fpr_warning(n_negatives=300, target_fpr=0.01) is None  # 3/0.01 = 300
    assert low_fpr_warning(n_negatives=299, target_fpr=0.01) is not None
