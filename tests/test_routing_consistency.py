"""
Regression test: predict() must route samples exactly as training did.

Training routes by bin index (bin > best_bin → right), where bins come from
Binner.transform (searchsorted side="right"). A value exactly equal to a bin
edge is therefore placed in the *upper* bin. predict() routes by float
threshold, so it must use `x < threshold → left`; using `<=` silently sends
every edge-valued sample to the wrong child. On discrete / ordinal-encoded
features (where quantile edges coincide with data values) this affected the
majority of rows and was the main cause of the classification AUC gap.
"""

import numpy as np
import pytest

from ibu_boost import ScreeningBooster
from ibu_boost.oblivious_tree import ObliviousTree
from ibu_boost.tree import ScreeningTree

# pre-0.7 defaults: these tests exercise mechanisms, not the tuning-free preset
LEGACY = dict(learning_rate=0.1, growth="depthwise", shrinkage=0.0, subsample=1.0, colsample_bytree=1.0)



def _discrete_data(seed=0, n=3000, with_missing=False):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 8, size=(n, 4)).astype(np.float64)   # heavy ties
    y = (X[:, 0] + 0.5 * X[:, 1] - X[:, 2] + rng.normal(0, 1, n)).astype(np.float32)
    if with_missing:
        X[rng.random((n, 4)) < 0.1] = np.nan
    return X, y


def _bin_route_nonoblivious(tree: ScreeningTree, X_binned: np.ndarray) -> np.ndarray:
    nodes = {n.node_id: n for n in tree._nodes}
    out = np.empty(len(X_binned), dtype=np.float32)
    for i, row in enumerate(X_binned):
        node = nodes[0]
        while not node.is_leaf:
            b = row[node.split_feature]
            if b < 0:
                right = node.default_dir == 1
            else:
                right = b > node.split_bin
            node = nodes[node.right_child if right else node.left_child]
        out[i] = node.leaf_value
    return out


def _bin_route_oblivious(tree: ObliviousTree, X_binned: np.ndarray) -> np.ndarray:
    leaf_idx = np.zeros(len(X_binned), dtype=np.int64)
    for s in tree._level_splits:
        b = X_binned[:, s.feat]
        right = np.where(b < 0, s.default_dir == 1, b > s.bin_idx)
        leaf_idx = leaf_idx * 2 + right.astype(np.int64)
    return tree._leaf_values[leaf_idx]


@pytest.mark.parametrize("with_missing", [False, True])
def test_nonoblivious_predict_matches_bin_routing(with_missing):
    X, y = _discrete_data(with_missing=with_missing)
    tree = ScreeningTree(max_depth=5, min_samples_leaf=20).fit(X, y)
    assert tree.n_leaves > 1
    Xb = tree._binner.transform(X)
    np.testing.assert_array_equal(tree.predict(X), _bin_route_nonoblivious(tree, Xb))


@pytest.mark.parametrize("with_missing", [False, True])
def test_oblivious_predict_matches_bin_routing(with_missing):
    X, y = _discrete_data(with_missing=with_missing)
    tree = ObliviousTree(max_depth=4, min_samples_leaf=20).fit(X, y)
    assert tree.depth > 0
    Xb = tree._binner.transform(X)
    np.testing.assert_array_equal(tree.predict(X), _bin_route_oblivious(tree, Xb))


@pytest.mark.parametrize("tree_type", ["non_oblivious", "oblivious"])
def test_boosting_reduces_train_loss_on_discrete_features(tree_type):
    """With correct routing, boosting on tied/discrete features must reduce
    training MSE substantially (mis-routed leaves would stall it)."""
    X, y = _discrete_data()
    m = ScreeningBooster(n_estimators=30, max_depth=4, tree_type=tree_type).fit(X, y)
    mse0 = float(np.mean((y - y.mean()) ** 2))
    mse = float(np.mean((y - m.predict(X)) ** 2))
    assert mse < 0.5 * mse0


@pytest.mark.parametrize("tree_type", ["non_oblivious", "oblivious"])
@pytest.mark.parametrize("with_missing", [False, True])
def test_train_predictions_match_predict(tree_type, with_missing, monkeypatch):
    """Booster.fit uses train_predictions() instead of predict(X_train);
    both must agree exactly."""
    from ibu_boost import ObliviousTree, ScreeningTree
    for cls in (ScreeningTree, ObliviousTree):   # keep the state for the check
        monkeypatch.setattr(cls, "release_train_state", lambda self: None)
    X, y = _discrete_data(with_missing=with_missing)
    m = ScreeningBooster(n_estimators=5, max_depth=5, tree_type=tree_type, **LEGACY).fit(X, y)
    for tree in m.trees_:
        np.testing.assert_array_equal(tree.train_predictions(len(X)), tree.predict(X))
