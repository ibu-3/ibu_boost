"""
Screening reduces to a single effective threshold on the normalised gain:

    rho > 0  <=>  s > 1 - 1/r  <=>  norm_gain > t,   t = tau * ln(r)

and rho is non-decreasing in norm_gain, so among accepted candidates the
selected split is the max-gain one. Hence (s_w, s_r) pairs with equal t must
produce identical models — including for tiny tau, where rho saturates to 1.0
in float32 (split selection must not depend on tied rho values).
"""

import numpy as np
import pytest

from ibu_boost import ScreeningBooster, ScreeningParams


def params_for_threshold(t: float, s_w: float, lam: float = 1.0) -> ScreeningParams:
    tau = np.exp(s_w) + 1e-6
    return ScreeningParams(s_w=s_w, s_r=float(np.log(np.expm1(t / tau))), lam=lam)


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 6))
    y = (np.sin(X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 0.5, 1500)).astype(np.float32)
    return X, y


@pytest.mark.parametrize("tree_type", ["non_oblivious", "oblivious"])
@pytest.mark.parametrize("t", [3e-4, 3e-3])
def test_only_threshold_matters(tree_type, t):
    X, y = _data()
    preds = [
        ScreeningBooster(n_estimators=20, tree_type=tree_type,
                         params=params_for_threshold(t, s_w)).fit(X, y).predict(X)
        for s_w in (-10.0, -6.0, -2.0, 0.0, 2.0)   # -10/-6: rho saturates in float32
    ]
    for p in preds[1:]:
        np.testing.assert_allclose(p, preds[0], atol=1e-5)


def test_higher_threshold_gives_smaller_trees():
    X, y = _data()
    leaves = []
    for t in (1e-4, 1e-2, 1e-1):
        m = ScreeningBooster(n_estimators=10, params=params_for_threshold(t, -2.0)).fit(X, y)
        leaves.append(np.mean([tr.n_leaves for tr in m.trees_]))
    assert leaves[0] > leaves[1] > leaves[2]


# ---------------------------------------------------------------------------
# gain_mode="chi2"
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["fraction", "chi2"])
def test_from_threshold_roundtrip(mode):
    for t in (1e-4, 0.01, 3.0, 50.0):
        p = ScreeningParams.from_threshold(t, gain_mode=mode)
        assert p.gain_mode == mode
        assert abs(p.threshold() - t) / t < 1e-6


def test_invalid_gain_mode():
    with pytest.raises(ValueError):
        ScreeningParams(gain_mode="nope")


def test_chi2_threshold_is_n_aware():
    """Same signal strength (fraction of variance), different N: a fixed chi2
    threshold should reject at small N and accept at large N, whereas a fixed
    fraction threshold decides the same way for both."""
    from ibu_boost.tree import ScreeningTree

    def root_split(n, params):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(n, 3))
        y = (0.1 * (X[:, 0] > 0) + rng.normal(0, 1, n)).astype(np.float32)
        t = ScreeningTree(max_depth=1, min_samples_leaf=20, params=params)
        t.fit_gradients(X, -y, np.ones(n, np.float32))  # boosting mode: standardised g
        return t.n_leaves > 1

    chi2 = ScreeningParams.from_threshold(16.0, gain_mode="chi2")
    assert not root_split(300, chi2) and root_split(30000, chi2)
    frac = ScreeningParams.from_threshold(1e-3, gain_mode="fraction")
    assert root_split(300, frac) == root_split(30000, frac)


def test_chi2_cpu_gpu_consistency():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    X, y = _data()
    for tree_type in ("non_oblivious", "oblivious"):
        p = ScreeningParams.from_threshold(8.0, gain_mode="chi2")
        cpu = ScreeningBooster(n_estimators=10, tree_type=tree_type, params=p).fit(X, y).predict(X)
        gpu = ScreeningBooster(n_estimators=10, tree_type=tree_type, params=p,
                               device="cuda").fit(X, y).predict(X)
        np.testing.assert_allclose(cpu, gpu, atol=1e-3)


def test_closed_form_gradients_match_finite_differences():
    from ibu_boost.screening_split import screening_split_numpy

    rng = np.random.default_rng(0)
    hG = rng.normal(size=(1, 3, 16)).astype(np.float32)
    hH = (rng.random((1, 3, 16)) + 0.5).astype(np.float32)
    base = dict(s_w=-1.0, s_r=-0.5, lam=1.0)
    out = screening_split_numpy(hG, hH, ScreeningParams(**base))
    h = 1e-3
    for name, key in (("s_w", "grad_sw"), ("s_r", "grad_sr")):
        up = screening_split_numpy(hG, hH, ScreeningParams(**{**base, name: base[name] + h}))["rho"]
        dn = screening_split_numpy(hG, hH, ScreeningParams(**{**base, name: base[name] - h}))["rho"]
        fd = (up - dn) / (2 * h)
        mask = (out["rho"] > 1e-3) & (up > 0) & (dn > 0)   # away from the trim kink
        assert mask.sum() > 3
        np.testing.assert_allclose(out[key][mask], fd[mask], rtol=2e-2, atol=1e-4)


def test_large_threshold_no_overflow():
    """Thresholds far beyond tau (r = exp(s_r)+1 would overflow) stay finite."""
    import warnings
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p = ScreeningParams(s_w=-2.0, s_r=200.0, gain_mode="chi2")  # t ≈ 27
        m = ScreeningBooster(n_estimators=3, params=p).fit(X, y)
    assert np.isfinite(m.predict(X)).all()
