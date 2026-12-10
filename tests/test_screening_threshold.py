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
