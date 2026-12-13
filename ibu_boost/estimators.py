"""
scikit-learn style estimators: ScreeningRegressor and ScreeningClassifier.

Thin wrappers around ScreeningBooster that follow scikit-learn's estimator
conventions, so they work with ``clone``, ``cross_val_score``,
``GridSearchCV``, ``Pipeline`` and friends:

* constructor arguments are stored unchanged (None stays None and resolves
  to the tuning-free preset at fit time);
* ``fit`` returns self; fitted attributes end in "_";
* ``ScreeningClassifier`` accepts any two labels (strings, bools, ...) and
  ``predict_proba`` returns an [n, 2] array;
* pandas DataFrames are accepted (``feature_names_in_``).

scikit-learn itself is optional: without it the classes still work (with
``get_params`` / ``set_params`` / ``score``), they just do not inherit from
sklearn's base classes.

    from ibu_boost import ScreeningClassifier
    clf = ScreeningClassifier().fit(X_train, y_train)
    clf.predict_proba(X_test)[:, 1]
"""

from __future__ import annotations

import inspect
from typing import Optional

import numpy as np

from .booster import ScreeningBooster, _sigmoid, _softmax

try:  # optional dependency
    from sklearn.base import BaseEstimator as _Base
    from sklearn.base import ClassifierMixin as _ClfMixin
    from sklearn.base import RegressorMixin as _RegMixin
    _HAVE_SKLEARN = True
except ImportError:  # pragma: no cover - exercised only without sklearn
    _HAVE_SKLEARN = False

    class _Base:
        """Minimal get_params / set_params (sklearn's BaseEstimator subset)."""

        @classmethod
        def _get_param_names(cls):
            sig = inspect.signature(cls.__init__)
            return sorted(p for p in sig.parameters if p != "self")

        def get_params(self, deep=True):
            return {k: getattr(self, k) for k in self._get_param_names()}

        def set_params(self, **params):
            valid = self._get_param_names()
            for k, v in params.items():
                if k not in valid:
                    raise ValueError(f"Invalid parameter {k!r} for {type(self).__name__}")
                setattr(self, k, v)
            return self

        def __repr__(self):
            args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
            return f"{type(self).__name__}({args})"

    class _RegMixin:
        _estimator_type = "regressor"

        def score(self, X, y, sample_weight=None):
            y = np.asarray(y, np.float64)
            p = self.predict(X).astype(np.float64)
            w = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, np.float64)
            ss_res = np.sum(w * (y - p) ** 2)
            ss_tot = np.sum(w * (y - np.average(y, weights=w)) ** 2)
            return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    class _ClfMixin:
        _estimator_type = "classifier"

        def score(self, X, y, sample_weight=None):
            ok = (self.predict(X) == np.asarray(y)).astype(np.float64)
            return float(np.average(ok, weights=sample_weight))


_NO_Y = object()


def _has_categorical(est, X) -> bool:
    from .categorical import find_categorical
    try:
        return bool(find_categorical(X, getattr(est, "categorical_features", None)))
    except (ValueError, TypeError, IndexError, AttributeError):
        return False


def _validate(est, X, y=_NO_Y, reset=True, y_numeric=False):
    """scikit-learn's standard input validation when sklearn is installed
    (messages, sparse / complex / empty input, feature_names_in_); else X
    (and y) go to ScreeningBooster, which validates them itself."""
    fitting = y is not _NO_Y
    if fitting and y is None:
        raise ValueError(f"{type(est).__name__} requires y to be passed, but the target y is None")
    if not _HAVE_SKLEARN:
        return X, (y if fitting else None)
    cat = _has_categorical(est, X)
    kw = dict(reset=reset, dtype=None if cat else np.float64,
              ensure_min_samples=2 if fitting else 1)
    if fitting:
        kw.update(y=y, y_numeric=y_numeric)
    fin = False if cat else "allow-nan"
    try:
        from sklearn.utils.validation import validate_data      # sklearn >= 1.6
        out = validate_data(est, X, ensure_all_finite=fin, **kw)
    except ImportError:                                          # older sklearn
        out = est._validate_data(X, force_all_finite=fin, **kw)
    if cat:     # checks / bookkeeping only: the booster encodes the raw input
        out = (X, out[1]) if fitting else X
    return out if fitting else (out, None)


# Booster arguments the wrappers expose (objective is set by the class).
_BOOSTER_ARGS = [p for p in inspect.signature(ScreeningBooster.__init__).parameters
                 if p not in ("self", "objective")]


class _ScreeningEstimator(_Base):
    """Shared fit plumbing; subclasses set _objective."""

    _objective = "regression"

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.03,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 20,
        num_bins: int = 255,
        params=None,
        tree_type: str = "non_oblivious",
        device: str = "cpu",
        auto_grid: Optional[tuple] = None,
        validation_fraction: float = 0.2,
        random_state: int = 0,
        auto_window: int = 10,
        early_stopping_rounds: Optional[int] = None,
        growth: Optional[str] = None,
        max_leaves: int = 63,
        shrinkage: Optional[float] = None,
        subsample: Optional[float] = None,
        colsample_bytree: Optional[float] = None,
        n_jobs: Optional[int] = None,
        categorical_features="auto",
        categorical_pairs=False,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.num_bins = num_bins
        self.params = params
        self.tree_type = tree_type
        self.device = device
        self.auto_grid = auto_grid
        self.validation_fraction = validation_fraction
        self.random_state = random_state
        self.auto_window = auto_window
        self.early_stopping_rounds = early_stopping_rounds
        self.growth = growth
        self.max_leaves = max_leaves
        self.shrinkage = shrinkage
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_jobs = n_jobs
        self.categorical_features = categorical_features
        self.categorical_pairs = categorical_pairs

    # -- fitting ---------------------------------------------------------- #

    def _new_booster(self, objective=None) -> ScreeningBooster:
        kw = {k: getattr(self, k) for k in _BOOSTER_ARGS}
        return ScreeningBooster(objective=objective or self._objective, **kw)

    def _fit_booster(self, X, y, eval_set, objective=None, sample_weight=None):
        if eval_set is not None:
            Xv, _ = _validate(self, eval_set[0], reset=False) if _HAVE_SKLEARN else (eval_set[0], None)
            eval_set = (Xv, eval_set[1])
        if sample_weight is not None and _HAVE_SKLEARN:
            from sklearn.utils.validation import _check_sample_weight
            sample_weight = _check_sample_weight(sample_weight, X, dtype=np.float64)
        self.booster_ = self._new_booster(objective).fit(X, y, eval_set=eval_set,
                                                         sample_weight=sample_weight)
        if not _HAVE_SKLEARN:          # sklearn's validate_data sets these itself
            self.n_features_in_ = self.booster_.n_features_in_
            if self.booster_.feature_names_in_ is not None:
                self.feature_names_in_ = self.booster_.feature_names_in_
        return self

    def _raw(self, X) -> np.ndarray:
        self._check_fitted()
        X, _ = _validate(self, X, reset=False)
        return self.booster_.predict(X).astype(np.float64)

    def _check_fitted(self):
        if not hasattr(self, "booster_"):
            msg = (f"This {type(self).__name__} instance is not fitted yet. "
                   "Call 'fit' before using this estimator.")
            if _HAVE_SKLEARN:
                from sklearn.exceptions import NotFittedError
                raise NotFittedError(msg)
            raise AttributeError(msg)

    # -- fitted information ------------------------------------------------ #

    @property
    def best_iteration_(self):
        """0-based best round with early stopping (None without)."""
        self._check_fitted()
        return self.booster_.best_iteration_

    def save(self, path) -> None:
        """Write the fitted estimator to ``path`` (load with ibu_boost.load).
        The file is a pickle: only load files you trust."""
        from .persistence import save
        save(self, path)

    @property
    def feature_importances_(self) -> np.ndarray:
        """Total screened split gain per feature, normalised to sum to 1
        (``booster_.feature_importance("split")`` gives split counts)."""
        self._check_fitted()
        return self.booster_.feature_importances_

    @property
    def n_trees_(self) -> int:
        self._check_fitted()
        return len(self.booster_.trees_)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True          # NaN = missing, learned direction
        if getattr(self, "categorical_features", None) is not None:
            tags.input_tags.categorical = True    # encoded (ibu_boost.categorical)
            tags.input_tags.string = True
        return tags

    def _more_tags(self):                         # scikit-learn < 1.6
        return {"allow_nan": True}


class ScreeningRegressor(_RegMixin, _ScreeningEstimator):
    """Screening Boosted Trees regressor (squared error), scikit-learn API.

    Parameters are those of ScreeningBooster (without ``objective``); the
    defaults are the tuning-free preset. ``fit(X, y, sample_weight=None,
    eval_set=None)``;
    ``eval_set=(X_val, y_val)`` enables ``early_stopping_rounds`` and is
    required by nothing else."""

    _objective = "regression"

    def fit(self, X, y, sample_weight=None, eval_set=None):
        X, y = _validate(self, X, y, y_numeric=True)
        return self._fit_booster(X, y, eval_set, sample_weight=sample_weight)

    def predict(self, X) -> np.ndarray:
        return self._raw(X)


class ScreeningClassifier(_ClfMixin, _ScreeningEstimator):
    """Screening Boosted Trees classifier, scikit-learn API.

    Labels can be any values (``classes_`` holds them, sorted). Two classes:
    log-loss, ``decision_function`` = log-odds of ``classes_[1]``. More:
    softmax cross-entropy with one tree per class per round,
    ``decision_function`` = [n, K] scores. ``predict_proba`` is always
    [n, n_classes]. Same parameters as ScreeningRegressor."""

    _objective = "binary"

    def fit(self, X, y, sample_weight=None, eval_set=None):
        X, y = _validate(self, X, y)
        if _HAVE_SKLEARN:
            from sklearn.utils.multiclass import check_classification_targets
            check_classification_targets(y)
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError(f"y must be 1-dimensional, got shape {y.shape}")
        if y.dtype.kind == "f" and not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinity")
        self.classes_, enc = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError(f"y has only 1 class ({self.classes_[0]!r}); need at least two")
        if eval_set is not None:
            yv = np.asarray(eval_set[1]).ravel()
            unknown = ~np.isin(yv, self.classes_)
            if unknown.any():
                raise ValueError(f"eval_set y has labels not in the training data: {np.unique(yv[unknown])[:5]}")
            eval_set = (eval_set[0], np.searchsorted(self.classes_, yv).astype(np.float32))
        objective = "binary" if len(self.classes_) == 2 else "multiclass"
        return self._fit_booster(X, enc.astype(np.float32), eval_set, objective, sample_weight)

    def decision_function(self, X) -> np.ndarray:
        return self._raw(X)

    def predict_proba(self, X) -> np.ndarray:
        raw = self.decision_function(X)
        if raw.ndim == 2:
            return _softmax(raw)
        p1 = _sigmoid(raw.astype(np.float32)).astype(np.float64)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        raw = self.decision_function(X)
        if raw.ndim == 2:
            return self.classes_[raw.argmax(axis=1)]
        return self.classes_[(raw > 0).astype(np.int64)]
