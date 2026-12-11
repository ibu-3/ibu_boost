import numpy as np
import pytest

from ibu_boost import ScreeningBooster


def _data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + 0.5 * np.sin(3 * X[:, 1]) + rng.normal(0, 1.0, n)).astype(np.float32)
    return X[:1000], y[:1000], X[1000:], y[1000:]


@pytest.mark.parametrize("objective", ["regression", "binary"])
def test_stops_and_truncates_to_best(objective):
    X, y, Xv, yv = _data()
    if objective == "binary":
        y, yv = (y > 0).astype(np.float32), (yv > 0).astype(np.float32)
    m = ScreeningBooster(n_estimators=2000, learning_rate=0.3, early_stopping_rounds=20,
                         objective=objective).fit(X, y, eval_set=(Xv, yv))
    assert len(m.eval_loss_) < 2000                       # stopped early
    assert len(m.trees_) == m.best_iteration_ + 1
    assert m.best_iteration_ == int(np.argmin(m.eval_loss_))
    assert len(m.eval_loss_) - 1 - m.best_iteration_ == 20


def test_truncated_model_matches_best_round_loss():
    X, y, Xv, yv = _data()
    m = ScreeningBooster(n_estimators=500, learning_rate=0.3, early_stopping_rounds=10).fit(
        X, y, eval_set=(Xv, yv))
    mse = float(np.mean((yv - m.predict(Xv)) ** 2))
    assert mse == pytest.approx(m.eval_loss_[m.best_iteration_], rel=1e-5)


def test_eval_set_without_early_stopping_trains_all_rounds():
    X, y, Xv, yv = _data()
    m = ScreeningBooster(n_estimators=30).fit(X, y, eval_set=(Xv, yv))
    assert len(m.trees_) == 30 and len(m.eval_loss_) == 30
