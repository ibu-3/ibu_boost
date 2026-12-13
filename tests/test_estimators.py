"""scikit-learn API (ScreeningRegressor / ScreeningClassifier), pandas input
and the multiclass objective."""

import numpy as np
import pytest

from ibu_boost import ScreeningBooster, ScreeningClassifier, ScreeningRegressor

sklearn = pytest.importorskip("sklearn")
from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import GridSearchCV, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.utils.estimator_checks import parametrize_with_checks  # noqa: E402

FAST = dict(n_estimators=30, learning_rate=0.3, min_samples_leaf=1)


def _data(n=600, f=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, f))
    y = X[:, 0] + np.sin(2 * X[:, 1]) + 0.3 * rng.normal(size=n)
    return X, y


_XFAIL = {
    # rows, not weights, are binned, subsampled and counted for
    # min_samples_leaf (as in LightGBM), so weight 2 != a duplicated row
    "check_sample_weight_equivalence_on_dense_data": "weights scale g/h; binning and row sampling count rows",
}


@parametrize_with_checks([ScreeningRegressor(**FAST), ScreeningClassifier(**FAST)],
                         expected_failed_checks=lambda est: _XFAIL)
def test_sklearn_compatible(estimator, check):
    check(estimator)


def test_regressor_matches_booster():
    X, y = _data()
    a = ScreeningRegressor(n_estimators=40).fit(X, y).predict(X)
    b = ScreeningBooster(n_estimators=40).fit(X, y).predict(X)
    np.testing.assert_array_equal(a, b.astype(np.float64))


def test_constructor_args_kept_and_clone():
    r = ScreeningRegressor()
    assert r.get_params()["shrinkage"] is None and r.get_params()["params"] is None
    c = clone(ScreeningRegressor(n_estimators=7, subsample=0.5))
    assert c.get_params()["n_estimators"] == 7 and c.get_params()["subsample"] == 0.5


def test_cross_val_grid_search_pipeline():
    X, y = _data()
    s = cross_val_score(ScreeningRegressor(**FAST), X, y, cv=3)
    assert s.mean() > 0.6
    gs = GridSearchCV(ScreeningRegressor(**FAST), {"max_leaves": [4, 16]}, cv=2).fit(X, y)
    assert gs.best_params_["max_leaves"] in (4, 16)
    pipe = make_pipeline(StandardScaler(), ScreeningRegressor(**FAST)).fit(X, y)
    assert pipe.score(X, y) > 0.7


def test_classifier_string_labels_and_proba():
    X, y = _data()
    lab = np.where(y > 0, "yes", "no")
    clf = ScreeningClassifier(**FAST).fit(X, lab)
    assert list(clf.classes_) == ["no", "yes"]
    p = clf.predict_proba(X)
    assert p.shape == (len(X), 2)
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert set(clf.predict(X)) <= {"no", "yes"}
    assert clf.score(X, lab) > 0.85
    # matches the raw booster (classes_[1] is the positive class)
    b = ScreeningBooster(objective="binary", **FAST).fit(X, (lab == "yes").astype(np.float32))
    np.testing.assert_allclose(p[:, 1], b.predict_proba(X), rtol=1e-6)


def test_multiclass():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(900, 5))
    y = np.digitize(X[:, 0] + 0.5 * X[:, 1], [-0.7, 0.0, 0.7])        # 4 classes
    lab = np.array(["a", "b", "c", "d"])[y]
    clf = ScreeningClassifier(**FAST).fit(X[:600], lab[:600])
    p = clf.predict_proba(X[600:])
    assert p.shape == (300, 4)
    np.testing.assert_allclose(p.sum(1), 1.0)
    assert clf.score(X[600:], lab[600:]) > 0.8
    assert clf.n_trees_ == 4 * 30
    # better than the class prior
    from sklearn.metrics import log_loss
    prior = np.bincount(y[:600]) / 600
    assert log_loss(lab[600:], p, labels=clf.classes_) < log_loss(lab[600:], np.tile(prior, (300, 1)), labels=clf.classes_) - 0.5


def test_multiclass_early_stopping():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(800, 4))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)        # 3 classes
    clf = ScreeningClassifier(n_estimators=400, learning_rate=0.3, early_stopping_rounds=10)
    clf.fit(X[:500], y[:500], eval_set=(X[500:], y[500:]))
    it = clf.best_iteration_
    assert it is not None and it < 399
    assert clf.n_trees_ == 3 * (it + 1)
    ev = clf.booster_.eval_loss_
    assert np.argmin(ev) == it


def test_multiclass_booster_two_classes_close_to_binary():
    """Softmax with 2 classes models the same thing as the logistic loss."""
    X, y = _data()
    yb = (y > 0).astype(np.float32)
    pm = ScreeningBooster(objective="multiclass", **FAST).fit(X, yb).predict_proba(X)[:, 1]
    pb = ScreeningBooster(objective="binary", **FAST).fit(X, yb).predict_proba(X)
    assert np.corrcoef(pm, pb)[0, 1] > 0.95


def test_multiclass_rejects_bad_labels():
    X, y = _data(100)
    with pytest.raises(ValueError):
        ScreeningBooster(objective="multiclass").fit(X, y)          # continuous


# --------------------------------------------------------------------- pandas
pd = pytest.importorskip("pandas")


def test_dataframe_input_and_names():
    X, y = _data()
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
    df["f5"] = df["f5"].astype("Float64")
    df.loc[::7, "f5"] = pd.NA                                         # nullable -> NaN
    df["flag"] = (X[:, 0] > 0)                                        # bool
    for est in (ScreeningRegressor(**FAST), ScreeningBooster(**FAST)):
        est.fit(df, y)
        assert list(est.feature_names_in_) == list(df.columns)
        p = est.predict(df)
        assert np.isfinite(p).all()
        with pytest.raises(ValueError):
            est.predict(df[df.columns[::-1]])                         # reordered columns
    Xn = df.to_numpy(dtype=np.float64, na_value=np.nan)
    np.testing.assert_array_equal(ScreeningBooster(**FAST).fit(df, y).predict(df),
                                  ScreeningBooster(**FAST).fit(Xn, y).predict(Xn))


def test_dataframe_non_numeric_rejected():
    X, y = _data(100)
    df = pd.DataFrame(X)
    df["s"] = "x"
    with pytest.raises((TypeError, ValueError)):
        ScreeningBooster(categorical_features=None, **FAST).fit(df, y)


def test_booster_input_checks():
    X, y = _data(100)
    b = ScreeningBooster(**FAST).fit(X, y)
    with pytest.raises(ValueError):
        b.predict(X[:, :3])
    with pytest.raises(ValueError):
        ScreeningBooster(**FAST).fit(X, y[:50])
    Xi = X.copy(); Xi[0, 0] = np.inf
    with pytest.raises(ValueError):
        ScreeningBooster(**FAST).fit(Xi, y)


# ---------------------------------------------------------- feature importance
@pytest.mark.parametrize("kw", [dict(), dict(tree_type="oblivious"), dict(growth="depthwise"),
                                dict(subsample=1.0, colsample_bytree=1.0)])
def test_feature_importances(kw):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1500, 6))
    y = 3 * X[:, 0] + np.sin(2 * X[:, 1]) + 0.3 * rng.normal(size=1500)
    m = ScreeningBooster(n_estimators=60, learning_rate=0.1, **kw).fit(X, y)
    fi = m.feature_importances_
    assert fi.shape == (6,) and abs(fi.sum() - 1) < 1e-9
    assert fi.argmax() == 0 and fi[1] > fi[2:].max()
    sp = m.feature_importance("split")
    n_splits = sum(len(t.split_stats()[0]) for t in m.trees_)
    assert sp.sum() == n_splits
    with pytest.raises(ValueError):
        m.feature_importance("cover")


def test_feature_importances_estimator_and_select_from_model():
    from sklearn.feature_selection import SelectFromModel
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1000, 8))
    y = (X[:, 2] + X[:, 5] > 0).astype(int)
    clf = ScreeningClassifier(**FAST).fit(X, y)
    assert set(np.argsort(clf.feature_importances_)[-2:]) == {2, 5}
    sel = SelectFromModel(ScreeningClassifier(**FAST), max_features=2, threshold=-np.inf).fit(X, y)
    assert set(np.flatnonzero(sel.get_support())) == {2, 5}
    # multiclass: importances pooled over the per-class trees
    y3 = np.digitize(X[:, 1], [-0.5, 0.5])
    mc = ScreeningClassifier(**FAST).fit(X, y3)
    assert mc.feature_importances_.argmax() == 1


# ------------------------------------------------------------- sample_weight
def test_sample_weight_ones_and_scale_invariance():
    X, y = _data()
    base = ScreeningBooster(**FAST).fit(X, y).predict(X)
    ones = ScreeningBooster(**FAST).fit(X, y, sample_weight=np.ones(len(y))).predict(X)
    np.testing.assert_allclose(ones, base, rtol=1e-5, atol=1e-5)
    # scaling all weights changes nothing material (chi2 screening is scale-free)
    two = ScreeningBooster(**FAST).fit(X, y, sample_weight=np.full(len(y), 2.0)).predict(X)
    assert np.corrcoef(two, base)[0, 1] > 0.99


def test_sample_weight_shifts_fit_towards_heavy_rows():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 3))
    grp = X[:, 2] > 0
    y = np.where(grp, 1.0, -1.0) * X[:, 0] + 0.1 * rng.normal(size=2000)   # opposite slopes
    Xc = X[:, :2]                                                           # group hidden
    w = np.where(grp, 10.0, 0.1)
    m = ScreeningBooster(**FAST).fit(Xc, y, sample_weight=w)
    p = m.predict(Xc)
    err_heavy = np.mean((p[grp] - y[grp]) ** 2); err_light = np.mean((p[~grp] - y[~grp]) ** 2)
    assert err_heavy < 0.5 * err_light


def test_zero_weight_rows_are_ignored_by_initial_score():
    X, y = _data()
    w = np.ones(len(y)); w[:100] = 0.0
    y2 = y.copy(); y2[:100] = 1e3                    # outliers with zero weight
    m = ScreeningBooster(**FAST).fit(X, y2, sample_weight=w)
    assert abs(m.base_score_ - y[100:].mean()) < 1e-4
    assert np.abs(m.predict(X[100:]) - y[100:]).mean() < 1.0


def test_classifier_sample_weight_and_multiclass():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(1200, 4))
    y = np.digitize(X[:, 0] + 1.5 * rng.normal(size=1200), [-0.5, 0.5])   # overlapping classes
    w = np.where(y == 2, 5.0, 1.0)
    a = ScreeningClassifier(**FAST).fit(X, y).predict_proba(X)[:, 2].mean()
    b = ScreeningClassifier(**FAST).fit(X, y, sample_weight=w).predict_proba(X)[:, 2].mean()
    assert b > a + 0.05                               # up-weighted class predicted more


@pytest.mark.parametrize("bad", [np.ones(10), -np.ones(600), np.full(600, np.nan), np.zeros(600)])
def test_sample_weight_validation(bad):
    X, y = _data()
    with pytest.raises(ValueError):
        ScreeningBooster(**FAST).fit(X, y, sample_weight=bad)
