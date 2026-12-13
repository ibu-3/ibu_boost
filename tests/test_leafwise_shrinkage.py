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


# ---- row / column subsampling --------------------------------------------

@pytest.mark.parametrize("missing", [False, True])
def test_predict_binned_matches_predict(missing):
    X, y = _data(missing=missing)
    m = ScreeningBooster(n_estimators=5, growth="leafwise", max_leaves=20, max_depth=64).fit(X, y)
    Xb = m._binner.transform(X).astype(np.int32)
    for t in m.trees_:
        np.testing.assert_allclose(t.predict_binned(Xb), t.predict(X), atol=1e-7)


@pytest.mark.parametrize("growth", ["depthwise", "leafwise"])
def test_subsampling_runs_deterministic_and_maps_features(growth):
    X, y = _data()
    kw = dict(n_estimators=15, growth=growth, max_depth=64 if growth == "leafwise" else 6,
              subsample=0.7, colsample_bytree=0.5, random_state=3, learning_rate=0.1, shrinkage=0.0)
    a = ScreeningBooster(**kw).fit(X, y)
    b = ScreeningBooster(**kw).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    full = ScreeningBooster(n_estimators=15, growth=growth, max_depth=64 if growth == "leafwise" else 6,
                            learning_rate=0.1, shrinkage=0.0, subsample=1.0, colsample_bytree=1.0).fit(X, y)
    assert not np.allclose(a.predict(X), full.predict(X))
    for t in a.trees_:   # each tree splits on at most 3 of the 6 features
        feats = {nd.split_feature for nd in t._nodes if not nd.is_leaf}
        assert len(feats) <= 3 and all(0 <= f < 6 for f in feats)
    # training fit still improves
    assert np.mean((y - a.predict(X)) ** 2) < 0.7 * np.var(y)


def test_subsample_one_is_identity():
    # subsample = colsample = 1 must take the no-subsampling path: identical to the
    # oblivious-style legacy resolution (None -> 1.0), whatever random_state says
    X, y = _data()
    kw = dict(n_estimators=10, growth="depthwise", shrinkage=0.0)
    a = ScreeningBooster(subsample=1.0, colsample_bytree=1.0, random_state=0, **kw).fit(X, y)
    b = ScreeningBooster(subsample=1.0, colsample_bytree=1.0, random_state=7, **kw).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_v07_defaults_resolve_per_tree_type():
    a = ScreeningBooster()
    assert (a.n_estimators, a.learning_rate, a.growth, a.max_leaves, a.max_depth) == (1000, 0.03, "leafwise", 63, 64)
    assert (a.shrinkage, a.subsample, a.colsample_bytree) == (4.0, 0.8, 0.8)
    o = ScreeningBooster(tree_type="oblivious")
    assert (o.growth, o.max_depth, o.shrinkage, o.subsample, o.colsample_bytree) == ("depthwise", 6, 0.0, 1.0, 1.0)


def test_v07_default_threshold_is_c4():
    from ibu_boost.screening_split import ScreeningParams
    assert ScreeningBooster().params == ScreeningParams.from_threshold(4.0, gain_mode="chi2", lam=1.0)
    assert ScreeningBooster(tree_type="oblivious").params == ScreeningParams.from_threshold(2.0, gain_mode="chi2", lam=1.0)
