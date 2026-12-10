"""min_samples_leaf must be enforced when *selecting* a split, not after.

Previously the max-gain candidate was chosen first and, if it violated
min_samples_leaf, the node became a leaf — even when valid candidates existed.
On noisy data, tail splits isolating a few samples often have the max gain,
so most nodes stopped growing (mean 2.4 leaves at max_depth=6).
"""

import numpy as np
import pytest

from ibu_boost import ScreeningBooster
from ibu_boost.screening_split import (
    ScreeningParams,
    build_count_histogram_numpy,
    build_histogram_numpy,
    build_missing_stats,
    screening_split_numpy,
)


def _noisy(seed=0, n=1500, missing=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (np.sin(X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 0.5, n)).astype(np.float32)
    if missing:
        X[rng.random(X.shape) < 0.15] = np.nan
    return X, y


@pytest.mark.parametrize("missing", [False, True])
def test_no_accepted_split_is_discarded(missing):
    X, y = _noisy(missing=missing)
    m = ScreeningBooster(n_estimators=10, max_depth=6, min_samples_leaf=20).fit(X, y)
    for tree in m.trees_:
        accepted = sum(1 for n in tree.diagnostics.nodes if n.split_found)
        assert accepted == tree.n_nodes - tree.n_leaves
        leaf_sizes = [len(n.sample_idx) for n in tree._nodes if n.is_leaf]
        assert min(leaf_sizes) >= 20
    assert np.mean([t.n_leaves for t in m.trees_]) > 10


def test_candidate_masking_numpy():
    """A single outlier gives the max-gain split at the edge; with min_child it
    must be skipped in favour of the best valid split."""
    rng = np.random.default_rng(0)
    n = 200
    X = np.sort(rng.normal(size=n))[:, None]
    g = np.where(np.arange(n) < n // 2, -0.3, 0.3).astype(np.float32)
    g[-1] = 50.0                                  # outlier in the last sample
    g -= g.mean(); g /= g.std()
    h = np.ones(n, dtype=np.float32)
    Xb = np.arange(n, dtype=np.int32)[:, None]    # one bin per sample
    nid = np.zeros(n, dtype=np.int32)
    hG, hH = build_histogram_numpy(Xb, g, h, nid, 1, n)
    Gm, Hm = build_missing_stats(Xb, g, h, nid, 1)
    hC, Cm = build_count_histogram_numpy(Xb, nid, 1, n)
    p = ScreeningParams(s_w=-2.0, s_r=-6.0)

    free = screening_split_numpy(hG, hH, p, Gm, Hm)
    assert free["best_bin"][0] == n - 2           # isolates the outlier

    masked = screening_split_numpy(hG, hH, p, Gm, Hm, hist_C=hC, C_miss=Cm, min_child=20)
    b = int(masked["best_bin"][0])
    assert masked["accepted_mask"][0]
    assert 20 - 1 <= b <= n - 20 - 1
