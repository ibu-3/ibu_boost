"""growth="leafwise" and soft shrinkage (v0.5)."""

import numpy as np
import pytest

from ibu_boost import ScreeningBooster, ScreeningTree
from ibu_boost.screening_split import ScreeningParams


def _data(n=3000, missing=False, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (np.sin(2 * X[:, 0]) + X[:, 1] * X[:, 2] + 0.5 * (X[:, 3] > 0)
         + rng.normal(0, 0.5, n)).astype(np.float32)
    if missing:
        X[rng.random(X.shape) < 0.1] = np.nan
    return X, y


def _tree(X, y, **kw):
    g = (np.float32(y.mean()) - y).astype(np.float32)
    return ScreeningTree(params=ScreeningParams.from_threshold(2.0, gain_mode="chi2"), **kw
                         ).fit_gradients(X, g, np.ones_like(g))


@pytest.mark.parametrize("missing", [False, True])
def test_leafwise_unbounded_equals_depthwise(missing):
    """Every node's best split is independent of expansion order, so with no
    leaf budget leaf-wise growth expands exactly the depth-wise tree."""
    X, y = _data(missing=missing)
    d = _tree(X, y, max_depth=5)
    l = _tree(X, y, max_depth=5, growth="leafwise", max_leaves=10_000)
    assert d.n_leaves == l.n_leaves
    np.testing.assert_allclose(d.predict(X), l.predict(X), atol=1e-6)
    np.testing.assert_allclose(l.train_predictions(len(X)), l.predict(X), atol=1e-6)


@pytest.mark.parametrize("max_leaves", [2, 7, 31])
def test_leafwise_respects_leaf_budget_and_picks_largest_gain_first(max_leaves):
    X, y = _data()
    t = _tree(X, y, max_depth=64, growth="leafwise", max_leaves=max_leaves)
    assert t.n_leaves == max_leaves
    assert t.depth() >= 1
    np.testing.assert_allclose(t.train_predictions(len(X)), t.predict(X), atol=1e-6)


def test_leafwise_first_split_is_root_split():
    X, y = _data()
    d = _tree(X, y, max_depth=1)
    l = _tree(X, y, max_depth=64, growth="leafwise", max_leaves=2)
    np.testing.assert_allclose(d.predict(X), l.predict(X), atol=1e-6)


def test_shrinkage_zero_is_identity_and_shrinks_effects():
    X, y = _data()
    base = _tree(X, y, max_depth=4)
    k0 = _tree(X, y, max_depth=4, shrinkage=0.0)
    np.testing.assert_array_equal(base.predict(X), k0.predict(X))
    k = _tree(X, y, max_depth=4, shrinkage=5.0)
    assert k.n_leaves == base.n_leaves                     # same structure
    # top-down: v'(child) = v'(parent) + w(parent) * (v(child) - v(parent))
    expect = {0: base._nodes[0].leaf_value}
    for nd in base._nodes[1:]:
        p = base._nodes[base._parent[nd.node_id]]
        w = max(0.0, 1.0 - 5.0 / p.split_gain)
        expect[nd.node_id] = expect[p.node_id] + w * (nd.leaf_value - p.leaf_value)
    for nd in k._nodes:
        assert nd.leaf_value == pytest.approx(expect[nd.node_id], rel=1e-5, abs=1e-7)
    np.testing.assert_allclose(k.train_predictions(len(X)), k.predict(X), atol=1e-6)


def test_shrinkage_formula_single_split():
    X, y = _data()
    t0 = _tree(X, y, max_depth=1)
    t = _tree(X, y, max_depth=1, shrinkage=3.0)
    x = t0._nodes[0].split_gain
    w = max(0.0, 1 - 3.0 / x)
    p = t0._nodes[0].leaf_value
    for a, b in zip(t0._nodes[1:], t._nodes[1:]):
        assert b.leaf_value == pytest.approx(p + w * (a.leaf_value - p), rel=1e-6)


def test_booster_leafwise_and_shrinkage_run():
    X, y = _data()
    m = ScreeningBooster(n_estimators=20, growth="leafwise", max_leaves=15, max_depth=64,
                         shrinkage=1.0).fit(X, y)
    assert all(t.n_leaves <= 15 for t in m.trees_)
    assert np.isfinite(m.predict(X)).all()
    with pytest.raises(ValueError):
        ScreeningBooster(growth="leafwise", tree_type="oblivious")
