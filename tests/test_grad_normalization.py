"""Per-node gradient normalisation ("weighted", default since v0.3.1).

g' = g / s (no centring), h' = h / mean(h). Scaling every gradient in a node
by one constant does not change the split ranking, so split selection must
match XGBoost's gain on the raw (g, h) with λ' = λ · mean(h). The previous
"centered" normalisation subtracted the unweighted mean of g, which changes
the ranking whenever h varies (classification).
"""

import numpy as np
import pytest

import ibu_boost.screening_split as ss
from ibu_boost.screening_split import (
    ScreeningParams,
    build_all_histograms_numpy,
    normalize_gh_numpy,
    screening_split_numpy,
)


def _raw_best_split(Xb, g, h, lam, B):
    """Exhaustive XGBoost-style gain on raw g/h: returns (feature, bin)."""
    best, arg = -np.inf, None
    G, H = g.sum(), h.sum()
    for f in range(Xb.shape[1]):
        for b in range(B - 1):
            left = Xb[:, f] <= b
            if left.sum() < 20 or (~left).sum() < 20:
                continue
            gl, hl = g[left].sum(), h[left].sum()
            gain = gl ** 2 / (hl + lam) + (G - gl) ** 2 / (H - hl + lam) - G ** 2 / (H + lam)
            if gain > best:
                best, arg = gain, (f, b)
    return arg


def _biased_node(seed):
    """A boosting node mid-training: the current model is biased (mean g != 0)
    and its hessians differ by feature 1; the remaining signal is on feature 0.
    This is where unweighted centring changes the ranking."""
    rng = np.random.default_rng(seed)
    n, F, B = 800, 4, 12
    Xb = rng.integers(0, B, size=(n, F)).astype(np.int32)
    p_model = np.where(Xb[:, 1] >= 6, 0.9, 0.3)
    p_true = np.clip(p_model - 0.25 + 0.04 * Xb[:, 0], 0.01, 0.99)
    y = (rng.random(n) < p_true).astype(np.float64)
    g = (p_model - y).astype(np.float32)
    h = (p_model * (1 - p_model)).astype(np.float32)
    return Xb, g, h, n, B


@pytest.mark.parametrize("seed", range(40))
def test_weighted_selection_matches_raw_gain_ranking(seed):
    Xb, g, h, n, B = _biased_node(seed)

    assert ss.GRAD_NORMALIZATION == "weighted"
    gn, hn = normalize_gh_numpy(g, h)
    nid = np.zeros(n, dtype=np.int64)
    hG, hH, hC, Gm, Hm, Cm = build_all_histograms_numpy(Xb, gn, hn, nid, 1, B)
    lam = 1.0
    out = screening_split_numpy(hG, hH, ScreeningParams.from_threshold(0.0, gain_mode="chi2", lam=lam),
                                Gm, Hm, hist_C=hC, C_miss=Cm, min_child=20)
    got = (int(out["best_feat"][0]), int(out["best_bin"][0]))
    # equivalent raw-scale λ: H' = H / mean(h)  =>  λ_raw = λ · mean(h)
    want = _raw_best_split(Xb, g.astype(np.float64), h.astype(np.float64), lam * float(h.mean()), B)
    assert got == want


def test_weighted_equals_centered_for_constant_hessian_ranking():
    """With h = 1 (MSE) and λ → 0 both normalisations rank splits identically."""
    rng = np.random.default_rng(0)
    g = rng.normal(1.5, 2.0, 500).astype(np.float32)
    h = np.ones(500, np.float32)
    gw, _ = normalize_gh_numpy(g, h)
    old = ss.GRAD_NORMALIZATION
    try:
        ss.GRAD_NORMALIZATION = "centered"
        gc, _ = normalize_gh_numpy(g, h)
    finally:
        ss.GRAD_NORMALIZATION = old
    # same scale s (variance around the mean), differ only by a constant shift
    np.testing.assert_allclose(np.std(gw), np.std(gc), rtol=1e-5)
    np.testing.assert_allclose(gw - gc, (gw - gc)[0], atol=1e-5)
