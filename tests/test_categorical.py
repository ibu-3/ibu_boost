"""Categorical features: out-of-fold target statistics + frequency."""

import numpy as np
import pytest

from ibu_boost import ScreeningBooster
from ibu_boost.categorical import CategoricalEncoder, find_categorical

pd = pytest.importorskip("pandas")

FAST = dict(n_estimators=80, learning_rate=0.2, min_samples_leaf=5)
EFF = {"tokyo": 2.0, "osaka": 1.0, "nagoya": 0.0, "sapporo": -1.0, "fukuoka": -2.0}


def _city_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    city = rng.choice(list(EFF), n)
    x = rng.normal(size=n)
    y = np.array([EFF[c] for c in city]) + x + 0.3 * rng.normal(size=n)
    return pd.DataFrame({"x": x, "city": pd.Categorical(city)}), y


def _r2(p, y):
    return 1 - np.mean((p - y) ** 2) / np.var(y)


def test_auto_detects_and_learns_category_effect():
    df, y = _city_data()
    m = ScreeningBooster(**FAST).fit(df[:2000], y[:2000])
    assert m._cat_encoder is not None and m._cat_encoder.cat_cols == [1]
    assert _r2(m.predict(df[2000:]), y[2000:]) > 0.9
    without = ScreeningBooster(**FAST).fit(df[["x"]][:2000], y[:2000])
    assert _r2(without.predict(df[["x"]][2000:]), y[2000:]) < 0.5
    fi = m.feature_importances_
    assert fi.shape == (2,) and fi[1] > 0.3                 # encoded columns map back


def test_out_of_fold_has_no_leakage():
    """Pure-noise high-cardinality ids: in-sample target means would let the
    model memorise y; out-of-fold encodings carry nothing."""
    rng = np.random.default_rng(1)
    n = 3000
    ids = rng.integers(0, 600, n).astype(str)
    y = rng.normal(size=n)
    df = pd.DataFrame({"id": ids})
    e = CategoricalEncoder([0], 1)
    E = e.fit_transform(df, y)
    assert abs(np.corrcoef(E[:, 0], y)[0, 1]) < 0.1


def test_missing_unseen_and_object_arrays():
    df, y = _city_data()
    df.loc[::40, "city"] = np.nan
    m = ScreeningBooster(**FAST).fit(df[:2000], y[:2000])
    new = df[:4].copy()
    new["city"] = pd.Categorical(["kobe", "tokyo", None, "kobe"])
    p = m.predict(new)
    assert np.isfinite(p).all()
    # unseen 'kobe' gets the prior: between the extreme cities
    tok = m.predict(df[:1].assign(city=pd.Categorical(["tokyo"])))[0]
    fuk = m.predict(df[:1].assign(city=pd.Categorical(["fukuoka"])))[0]
    x0 = df["x"].iloc[0]
    kobe = m.predict(pd.DataFrame({"x": [x0], "city": pd.Categorical(["kobe"])}))[0]
    assert fuk < kobe < tok
    # the same data as an object array (no pandas types) gives the same model
    A = df.to_numpy(dtype=object)
    p_obj = ScreeningBooster(**FAST).fit(A[:2000], y[:2000]).predict(A[2000:])
    np.testing.assert_allclose(p_obj, m.predict(df[2000:]), rtol=1e-5, atol=1e-5)


def test_explicit_columns_numeric_codes():
    df, y = _city_data()
    codes = df["city"].cat.codes.to_numpy().astype(float)
    X = np.column_stack([df["x"].to_numpy(), codes])
    m = ScreeningBooster(categorical_features=[1], **FAST).fit(X[:2000], y[:2000])
    assert _r2(m.predict(X[2000:]), y[2000:]) > 0.9
    assert find_categorical(X, "auto") == []
    assert find_categorical(df, ["city"]) == [1]
    with pytest.raises(ValueError):
        find_categorical(df, ["nope"])
    with pytest.raises(TypeError):
        ScreeningBooster(categorical_features=None, **FAST).fit(df, y)


def test_binary_and_multiclass_targets():
    from ibu_boost import ScreeningClassifier
    df, y = _city_data()
    yb = np.where(y > 0, "pos", "neg")
    clf = ScreeningClassifier(**FAST).fit(df[:2000], yb[:2000])
    assert clf.score(df[2000:], yb[2000:]) > 0.85
    y3 = np.digitize(y, [-1, 1])
    mc = ScreeningClassifier(**FAST).fit(df[:2000], y3[:2000])
    assert mc.booster_._cat_encoder.n_targets_ == 3
    assert mc.score(df[2000:], y3[2000:]) > 0.75


def test_sklearn_pipeline_with_strings():
    from sklearn.model_selection import cross_val_score
    from ibu_boost import ScreeningRegressor
    df, y = _city_data(1500)
    df["city"] = df["city"].astype(object)
    s = cross_val_score(ScreeningRegressor(**FAST), df, y, cv=3)
    assert s.mean() > 0.85


def test_hybrid_codes_for_few_levels_target_stats_for_many():
    rng = np.random.default_rng(7)
    n = 3000
    few = rng.choice(["b", "a", "c"], n)
    many = rng.integers(0, 200, n).astype(str)
    df = pd.DataFrame({"few": pd.Categorical(few, categories=["c", "a", "b"]), "many": many})
    y = rng.normal(size=n)
    e = CategoricalEncoder([0, 1], 2)
    E = e.fit_transform(df, y)
    assert [t["mode"] for t in e.tables_] == ["codes", "target"]
    assert E.shape[1] == 1 + 2                                   # code | ts + freq
    np.testing.assert_array_equal(E[:5, 0], [{"c": 0, "a": 1, "b": 2}[v] for v in few[:5]])
    np.testing.assert_array_equal(e.importance_to_columns(np.array([1.0, 2.0, 3.0])), [1.0, 5.0])
    new = pd.DataFrame({"few": pd.Categorical(["z", None]), "many": ["0", "zzz"]})
    T = e.transform(new)
    assert np.isnan(T[:, 0]).all()                               # unseen / missing level -> NaN
    assert T[1, 1] == pytest.approx(e.prior_[0])                 # unseen -> prior


def test_categorical_pairs_capture_interactions():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(3)
    n = 6000
    a = rng.integers(0, 60, n).astype(str)
    b = rng.integers(0, 60, n).astype(str)
    y = ((a.astype(int) % 2) ^ (b.astype(int) % 2)).astype(float)       # pure interaction
    df = pd.DataFrame({"a": a, "b": b, "x": rng.normal(size=n)})
    auc = {}
    for pairs in (False, True):
        m = ScreeningBooster(objective="binary", n_estimators=150, learning_rate=0.1,
                             categorical_pairs=pairs).fit(df[:4000], y[:4000])
        auc[pairs] = roc_auc_score(y[4000:], m.predict_proba(df[4000:]))
        fi = m.feature_importances_
        assert fi.shape == (3,) and abs(fi.sum() - 1) < 1e-9
    assert auc[False] < 0.7 < 0.9 < auc[True]
    assert len(m._cat_encoder.pairs_) == 1
