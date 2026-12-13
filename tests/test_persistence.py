"""save / load round trips."""

import pickle

import numpy as np
import pytest

import ibu_boost
from ibu_boost import ScreeningBooster, ScreeningClassifier, ScreeningRegressor


def _data(n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    X[rng.random(X.shape) < 0.05] = np.nan
    y = np.nan_to_num(X[:, 0]) + np.sin(np.nan_to_num(X[:, 1])) + 0.3 * rng.normal(size=n)
    return X, y


@pytest.mark.parametrize("kw", [dict(), dict(tree_type="oblivious"), dict(growth="depthwise")])
def test_booster_round_trip(tmp_path, kw):
    X, y = _data()
    m = ScreeningBooster(n_estimators=40, **kw).fit(X, y)
    m.save(tmp_path / "m.ibu")
    m2 = ibu_boost.load(tmp_path / "m.ibu")
    np.testing.assert_array_equal(m.predict(X), m2.predict(X))
    np.testing.assert_array_equal(m.feature_importances_, m2.feature_importances_)


def test_estimators_and_categorical_round_trip(tmp_path):
    pd = pytest.importorskip("pandas")
    X, y = _data()
    df = pd.DataFrame(X, columns=list("abcde"))
    df["g"] = pd.Categorical(np.where(y > 0, "u", "v"))
    reg = ScreeningRegressor(n_estimators=30).fit(df, y)
    reg.save(tmp_path / "r.ibu")
    r2 = ibu_boost.load(tmp_path / "r.ibu")
    np.testing.assert_array_equal(reg.predict(df), r2.predict(df))
    lab = np.digitize(y, [-0.5, 0.5])
    clf = ScreeningClassifier(n_estimators=30).fit(X, np.array(["a", "b", "c"])[lab])
    clf.save(tmp_path / "c.ibu")
    c2 = ibu_boost.load(tmp_path / "c.ibu")
    np.testing.assert_array_equal(clf.predict_proba(X), c2.predict_proba(X))
    assert list(c2.classes_) == ["a", "b", "c"]


def test_pickle_drops_caches():
    X, y = _data()
    m = ScreeningBooster(n_estimators=20).fit(X, y)
    m.predict(X)                                       # builds the _arrays caches
    m2 = pickle.loads(pickle.dumps(m))
    assert all(t.__dict__.get("_arrays") is None for t in m2.trees_)
    np.testing.assert_array_equal(m.predict(X), m2.predict(X))


def test_rejects_foreign_and_warns_on_version(tmp_path):
    p = tmp_path / "x.pkl"
    pickle.dump({"hello": 1}, open(p, "wb"))
    with pytest.raises(ValueError):
        ibu_boost.load(p)
    X, y = _data()
    m = ScreeningBooster(n_estimators=5).fit(X, y)
    q = tmp_path / "old.ibu"
    with open(q, "wb") as f:
        pickle.dump(dict(tag="ibu_boost-model", format=1, version="0.0.1", cls="ScreeningBooster"), f)
        pickle.dump(m, f)
    with pytest.warns(UserWarning):
        ibu_boost.load(q)
