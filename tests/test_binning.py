"""Binner tests — every distinct value of a low-cardinality feature must be
separable, and high-cardinality features must respect num_bins."""

import numpy as np
import pytest

from ibu_boost.binning import MISSING_BIN, Binner

# pre-0.7 defaults: these tests exercise mechanisms, not the tuning-free preset
LEGACY = dict(learning_rate=0.1, growth="depthwise", shrinkage=0.0, subsample=1.0, colsample_bytree=1.0)



@pytest.mark.parametrize("values", [[0, 1], [1, 2, 3], [0, 1, 2, 3, 4, 5, 6]])
def test_low_cardinality_one_bin_per_value(values):
    rng = np.random.default_rng(0)
    X = rng.choice(values, size=(5000, 1)).astype(np.float64)
    b = Binner(255).fit(X)
    Xb = b.transform(X)
    assert b.num_bins_per_feature() == [len(values)]
    # each distinct value maps to its own bin, in order
    for i, v in enumerate(values):
        assert np.all(Xb[X[:, 0] == v, 0] == i)


def test_binary_feature_is_splittable_by_tree():
    """A pure binary signal must be learned (it was previously a single bin)."""
    from ibu_boost import ScreeningBooster

    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(4000, 3)).astype(np.float64)
    y = (X[:, 1] + rng.normal(0, 0.1, 4000)).astype(np.float32)
    m = ScreeningBooster(n_estimators=20, max_depth=2, **LEGACY).fit(X, y)
    mse = float(np.mean((y - m.predict(X)) ** 2))
    assert mse < 0.05


def test_high_cardinality_respects_num_bins():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20000, 2))
    b = Binner(64).fit(X)
    Xb = b.transform(X)
    assert all(k <= 64 for k in b.num_bins_per_feature())
    assert Xb.min() >= 0 and Xb.max() <= 63
    # roughly equal-frequency
    counts = np.bincount(Xb[:, 0])
    assert counts.min() > 0.5 * counts.mean()


def test_threshold_matches_transform():
    """x < threshold(f, b)  <=>  bin(x) <= b, for every training value."""
    rng = np.random.default_rng(1)
    X = np.c_[rng.integers(0, 10, 3000), rng.normal(size=3000)].astype(np.float64)
    b = Binner(32).fit(X)
    Xb = b.transform(X)
    for f in range(2):
        for k in range(b.num_bins_per_feature()[f] - 1):
            np.testing.assert_array_equal(X[:, f] < b.threshold(f, k), Xb[:, f] <= k)


def test_missing_and_constant():
    X = np.array([[np.nan, 5.0], [1.0, 5.0], [2.0, 5.0], [np.inf, 5.0]])
    b = Binner(255).fit(X)
    Xb = b.transform(X)
    assert Xb[0, 0] == MISSING_BIN and Xb[3, 0] == MISSING_BIN
    assert list(Xb[1:3, 0]) == [0, 1]
    assert b.num_bins_per_feature()[1] == 1
    assert np.all(Xb[:, 1] == 0)


# --- greedy (LightGBM-style) binning -------------------------------------------------

def test_greedy_keeps_bins_under_heavy_ties():
    # half the rows are exactly 0: percentile cuts collapse, greedy cuts do not
    rng = np.random.default_rng(0)
    x = np.concatenate([np.zeros(5000), rng.normal(size=5000)])[:, None]
    q = Binner(255, method="quantile").fit(x).num_bins_per_feature()[0]
    g = Binner(255, method="greedy").fit(x).num_bins_per_feature()[0]
    assert g > 1.5 * q
    assert g <= 255
    xb = Binner(255).fit_transform(x)[:, 0]
    assert (xb == xb[np.argmin(np.abs(x[:, 0]))]).sum() == 5000   # the tied value has its own bin


def test_greedy_cuts_lie_between_distinct_values_and_are_balanced():
    rng = np.random.default_rng(1)
    x = rng.exponential(size=(20000, 1))
    b = Binner(64).fit(x)
    cuts = b.bin_edges_[0][1:-1]
    assert np.all(np.diff(cuts) > 0)
    assert len(cuts) <= 63
    counts = np.bincount(b.transform(x)[:, 0])
    assert counts.max() < 2 * len(x) / len(counts)


def test_greedy_respects_bin_budget_with_many_big_values():
    # 300 distinct values, each frequent enough to "deserve" its own bin under 255 bins
    x = np.repeat(np.arange(300.0), 50)[:, None]
    b = Binner(255).fit(x)
    assert b.num_bins_per_feature()[0] <= 255


def test_low_cardinality_identical_across_methods():
    x = np.array([[0.0], [1.0], [1.0], [2.0], [np.nan]])
    for m in ("greedy", "quantile"):
        b = Binner(255, method=m).fit(x)
        np.testing.assert_array_equal(b.transform(x)[:, 0], [0, 1, 1, 2, MISSING_BIN])


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        Binner(255, method="kmeans")
