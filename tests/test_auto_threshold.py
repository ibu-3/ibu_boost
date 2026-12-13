"""Learned screening threshold (params="auto").

Key property: the threshold only decides acceptance, never which split is
chosen, so growing with threshold c == growing with c=0 then prune(c).
"""

import numpy as np
import pytest

from ibu_boost import ScreeningBooster, ScreeningParams
from ibu_boost.oblivious_tree import ObliviousTree
from ibu_boost.tree import ScreeningTree

# pre-0.7 defaults: these tests exercise mechanisms, not the tuning-free preset
LEGACY = dict(learning_rate=0.1, growth="depthwise", shrinkage=0.0, subsample=1.0, colsample_bytree=1.0)



def _data(n=3000, seed=0, missing=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (np.sin(X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 1.0, n)).astype(np.float32)
    if missing:
        X[rng.random(X.shape) < 0.1] = np.nan
    return X, y


def _grow(cls, c, X, g, h, **kw):
    t = cls(max_depth=6, min_samples_leaf=20,
            params=ScreeningParams.from_threshold(c, gain_mode="chi2"), **kw)
    return t.fit_gradients(X, g, h)


@pytest.mark.parametrize("cls", [ScreeningTree, ObliviousTree])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("c", [1.0, 4.0, 16.0, 64.0])
def test_prune_equals_growing_with_threshold(cls, missing, c):
    X, y = _data(missing=missing)
    g = (np.float32(y.mean()) - y).astype(np.float32)
    h = np.ones_like(g)
    direct = _grow(cls, c, X, g, h)
    full = _grow(cls, 0.0, X, g, h)
    np.testing.assert_allclose(full.predict(X, prune_below=c), direct.predict(X), atol=1e-6)
    full.prune(c)
    np.testing.assert_allclose(full.predict(X), direct.predict(X), atol=1e-6)
    np.testing.assert_allclose(full.train_predictions(len(X)), direct.predict(X), atol=1e-6)
    assert full.n_leaves == direct.n_leaves


@pytest.mark.parametrize("tree_type", ["non_oblivious", "oblivious"])
@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_auto_runs_and_records_thresholds(tree_type, objective):
    X, y = _data()
    if objective == "binary":
        y = (y > np.median(y)).astype(np.float32)
    m = ScreeningBooster(n_estimators=15, params="auto", tree_type=tree_type, **LEGACY,
                         objective=objective).fit(X, y)
    assert len(m.thresholds_) == 15 == len(m.trees_) == len(m.best_thresholds_)
    assert all(c in m.auto_grid for c in m.best_thresholds_)
    assert all(0.0 <= c <= max(m.auto_grid) for c in m.thresholds_)
    assert m.eval_loss_[-1] < m.eval_loss_[0]
    assert np.isfinite(m.predict(X)).all()


def test_auto_uses_eval_set():
    X, y = _data()
    m = ScreeningBooster(n_estimators=5, params="auto", **LEGACY).fit(X[:2000], y[:2000],
                                                             eval_set=(X[2000:], y[2000:]))
    assert len(m.thresholds_) == 5


def test_auto_pure_noise_rejects_everything():
    """On pure-noise targets the learned threshold should reject (almost) all
    trees rather than fit noise."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 5))
    y = rng.normal(size=3000).astype(np.float32)
    m = ScreeningBooster(n_estimators=40, params="auto", **LEGACY).fit(X, y)
    assert m.thresholds_[-1] > 100            # threshold has risen far above 2
    assert sum(t.n_leaves == 1 for t in m.trees_[-20:]) >= 18



def test_auto_does_not_stall_on_clean_signal():
    """Regression: greedy per-round selection used to reject one tree by
    chance and then reject every later (identical) tree. With the smoothed
    threshold, training continues while there is signal left; stopping
    (threshold rising to reject everything) needs sustained evidence."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 4))
    y = (X[:, 0] + np.sin(2 * X[:, 1]) + rng.normal(0, 0.3, 2000)).astype(np.float32)
    m = ScreeningBooster(n_estimators=40, params="auto", **LEGACY).fit(X, y)
    assert all(t.n_leaves > 1 for t in m.trees_[:30])


def test_invalid_params_string():
    with pytest.raises(ValueError):
        ScreeningBooster(params="nope")
