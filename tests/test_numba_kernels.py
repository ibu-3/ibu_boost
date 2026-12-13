"""Compiled CPU kernels (numba) vs the NumPy reference."""

import numpy as np
import pytest

from ibu_boost import _numba_kernels as nb
from ibu_boost import tree as tree_mod
from ibu_boost.booster import ScreeningBooster
from ibu_boost.screening_split import ScreeningParams, best_split_numpy, build_all_histograms_numpy

pytestmark = pytest.mark.skipif(not nb.AVAILABLE, reason="numba not installed")


def _data(rng, n, F, B, miss):
    X = rng.integers(0, B, (n, F)).astype(np.int32)
    if miss:
        X[rng.random((n, F)) < 0.1] = -1
    g = (rng.normal(size=n) + 0.5 * (X[:, 0] > B // 2)).astype(np.float32)
    h = rng.uniform(0.2, 1.0, n).astype(np.float32)
    return X, g, h


@pytest.mark.parametrize("miss", [False, True])
def test_hist_rows_exact(miss):
    rng = np.random.default_rng(0)
    X, g, h = _data(rng, 3000, 7, 40, miss)
    lab = rng.integers(0, 3, len(X))
    got = nb.hist_rows(X, g, h, np.arange(len(X)), lab, 3, 40)
    # reference: sequential float64 bincount over (node, feature, bin)
    n, F = X.shape
    flat = (lab[:, None] * F + np.arange(F)) * 40 + X
    ok = X >= 0
    ref = [np.bincount(flat[ok], weights=np.broadcast_to(w[:, None], X.shape)[ok].astype(np.float64),
                       minlength=3 * F * 40) for w in (g, h, np.ones(n))]
    np.testing.assert_array_equal(got, np.stack(ref).reshape(3, 3, F, 40))
    hG, *_ = build_all_histograms_numpy(X, g, h, lab, 3, 40)      # NumPy path: float32 of the same
    np.testing.assert_array_equal(got[0].astype(np.float32), hG)


@pytest.mark.parametrize("trial", range(60))
def test_evaluate_nodes_matches_float64_reference(trial):
    rng = np.random.default_rng(trial)
    miss = trial % 2 == 1
    P = ScreeningParams.from_threshold([0.0, 2.0, 4.0][trial % 3],
                                       gain_mode="fraction" if trial % 5 == 0 else "chi2")
    K, F, B, n = 2, int(rng.integers(1, 12)), int(rng.integers(3, 120)), int(rng.integers(30, 800))
    X, g, h = _data(rng, n, F, B, miss)
    lab = rng.integers(0, K, n)
    raw = nb.hist_rows(X, g, h, np.arange(n), lab, K, B)
    nk = np.bincount(lab, minlength=K).astype(float)
    Gk = np.bincount(lab, g.astype(float), K); Hk = np.bincount(lab, h.astype(float), K)
    a, b = rng.uniform(0.5, 2, K), rng.uniform(0.5, 2, K)
    c = rng.normal(size=K) * 0.1 * (trial % 4 == 0)
    msl = [0, 5, 20][trial % 3]
    o = nb.evaluate_nodes(raw[0], raw[1], raw[2], nk, Gk, Hk, a, c, b, 1.0, P.tau(), P.log_r(),
                          P.gain_mode == "chi2", float(msl), miss, True)
    rG, rH, rC = raw
    Cm = nk[:, None] - rC.sum(-1); nm = Cm < 0.5
    Gm = Gk[:, None] - rG.sum(-1); Hm = Hk[:, None] - rH.sum(-1)
    Gm[nm] = 0; Hm[nm] = 0; Cm[nm] = 0
    r = best_split_numpy(a[:, None, None] * (rG - c[:, None, None] * rC), b[:, None, None] * rH, P,
                         a[:, None] * (Gm - c[:, None] * Cm), b[:, None] * Hm, rC, Cm, msl)
    np.testing.assert_array_equal(o[0], r["best_feat"])
    np.testing.assert_array_equal(o[1], r["best_bin"])
    np.testing.assert_array_equal(o[3], r["best_default_dir"])
    np.testing.assert_array_equal(o[5] > 0, r["accepted_mask"])
    np.testing.assert_allclose(o[2], r["best_gain"], rtol=1e-6, atol=1e-9)
    np.testing.assert_array_equal(o[7], [len(v) for v in r["rho_pos"]])


@pytest.mark.parametrize("growth", ["leafwise", "depthwise"])
def test_booster_close_to_numpy_path(growth, monkeypatch):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1500, 6)); X[rng.random(X.shape) < 0.05] = np.nan
    y = (np.nan_to_num(X[:, 0]) + np.sin(np.nan_to_num(X[:, 1])) + 0.3 * rng.normal(size=1500)).astype(np.float32)
    kw = dict(n_estimators=60, growth=growth, learning_rate=0.1)
    fast = ScreeningBooster(**kw).fit(X[:1000], y[:1000]).predict(X[1000:])
    monkeypatch.setattr(tree_mod, "USE_NUMBA", False)
    ref = ScreeningBooster(**kw).fit(X[:1000], y[:1000]).predict(X[1000:])
    mse = lambda p: float(np.mean((y[1000:] - p) ** 2))
    assert abs(mse(fast) - mse(ref)) < 0.02 * mse(ref)
    assert np.corrcoef(fast, ref)[0, 1] > 0.99


@pytest.mark.parametrize("kw", [
    dict(),                                                    # v0.7 defaults (leafwise, subsampling)
    dict(max_depth=4, max_leaves=12, shrinkage=0.0),          # depth-limited
    dict(objective="binary"),
])
def test_compiled_grower_bit_identical_to_loop(kw, monkeypatch):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(1200, 5)); X[rng.random(X.shape) < 0.08] = np.nan
    z = np.nan_to_num(X[:, 0]) + np.sin(np.nan_to_num(X[:, 1])) + 0.5 * rng.normal(size=1200)
    y = (z > 0).astype(np.float32) if kw.get("objective") == "binary" else z.astype(np.float32)
    kw = dict(n_estimators=25, **kw)

    def fit():
        m = ScreeningBooster(**kw).fit(X[:900], y[:900])
        diag = [(d.node_id, d.n_samples, d.n_candidates, d.n_accepted, d.rho_max, d.split_found)
                for t in m.round_diagnostics_ for d in t.nodes]
        return m.predict(X[900:]), diag

    fast, dfast = fit()
    monkeypatch.setattr(tree_mod, "USE_COMPILED_GROWER", False)
    ref, dref = fit()
    np.testing.assert_array_equal(fast, ref)
    assert dfast == dref


def test_light_diagnostics_same_tree_and_counts(monkeypatch):
    """FULL_DIAGNOSTICS only adds rho_mean / rho_median; the trees, n_accepted
    and rho_max are identical without it."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(1500, 6))
    y = (X[:, 0] + np.sin(X[:, 1]) + 0.5 * rng.normal(size=1500)).astype(np.float32)

    def fit(full):
        monkeypatch.setattr(tree_mod, "FULL_DIAGNOSTICS", full)
        m = ScreeningBooster(n_estimators=20).fit(X[:1000], y[:1000])
        nodes = [d for t in m.round_diagnostics_ for d in t.nodes]
        return m.predict(X[1000:]), nodes

    p_full, d_full = fit(True)
    p_light, d_light = fit(False)
    np.testing.assert_array_equal(p_full, p_light)
    assert [(d.node_id, d.n_accepted, d.rho_max, d.split_found) for d in d_full] == \
           [(d.node_id, d.n_accepted, d.rho_max, d.split_found) for d in d_light]
    assert any(d.n_accepted > 0 and np.isfinite(d.rho_median) for d in d_full)
    assert all(np.isnan(d.rho_median) for d in d_light)


@pytest.mark.parametrize("missing", [False, True])
def test_threads_do_not_change_the_model(missing):
    """n_jobs only splits features across threads; trees and diagnostics
    are identical for any thread count."""
    rng = np.random.default_rng(9)
    X = rng.normal(size=(1500, 30))        # 30 x 255 cells: threads are used
    if missing:
        X[rng.random(X.shape) < 0.05] = np.nan
    y = (np.nan_to_num(X[:, 0]) + np.sin(np.nan_to_num(X[:, 1])) + 0.5 * rng.normal(size=1500)).astype(np.float32)
    out = []
    for nj in (1, 3, None):
        m = ScreeningBooster(n_estimators=15, n_jobs=nj).fit(X[:1000], y[:1000])
        out.append((m.predict(X[1000:]),
                    [(d.node_id, d.n_accepted, d.rho_max) for t in m.round_diagnostics_ for d in t.nodes]))
    for p, d in out[1:]:
        np.testing.assert_array_equal(p, out[0][0])
        assert d == out[0][1]
