"""
Categorical features: out-of-fold target statistics + frequency.

Each categorical column becomes numeric columns the trees split on as usual:

* target statistic(s): the smoothed mean of the target per category,
  ``(sum_y + a * prior) / (count + a)`` (weighted with sample_weight). For
  the training rows it is computed out-of-fold (``n_folds`` random folds),
  so a row's own label never enters its encoding (the CatBoost /
  target-encoding leakage problem); new rows use all training rows.
  Regression and binary: one column (mean of y); multiclass: one column per
  class (class frequencies).
* frequency: the category's share of the training rows.

Columns with at most CODES_MAX_LEVELS levels are encoded as ordinal codes
instead (missing / unseen -> NaN). With ``pairs`` (categorical_pairs), every
pair of categorical columns is added as one more categorical column (keys
"a|b", always target statistics): this captures interactions between ID-like
columns (Amazon employee access: AUC 0.788 -> 0.810) but is not a safe
default (benchmarks/REPORT_categorical.md).

Missing values form their own category; categories not seen in fit get
the prior and frequency 0. Splits stay ordinary threshold splits, so the
chi2 screening keeps its meaning (a native "best subset of categories"
split would be selected over far more candidates).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

_MISSING = "__ibu_missing__"


def _is_missing(v) -> bool:
    if v is None:
        return True
    try:
        return bool(v != v)          # NaN, pd.NA raises -> not missing? handled below
    except TypeError:                # pd.NA: ambiguous truth value
        return True


def _column(X, j):
    """Column j of a DataFrame or 2-D array as an object array."""
    if hasattr(X, "iloc"):
        return X.iloc[:, j].to_numpy(dtype=object)
    return np.asarray(X, dtype=object)[:, j]


def _keys(col: np.ndarray) -> np.ndarray:
    """Hashable keys: missing values -> _MISSING, numbers kept as numbers."""
    out = np.empty(len(col), dtype=object)
    for i, v in enumerate(col):
        out[i] = _MISSING if _is_missing(v) else v
    return out


#: Categorical columns with at most this many levels (missing excluded) are
#: encoded as ordinal codes, the others as target statistics + frequency.
CODES_MAX_LEVELS: int = 32

#: categorical_pairs=True: pairs are formed when there are at most this many
#: categorical columns (45 pairs).
PAIRS_DEFAULT_MAX_COLS: int = 10


def _pair_keys(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.char.add(np.char.add(a.astype(str), "\x1f"), b.astype(str)).astype(object)


def _codes(skeys: np.ndarray, cmap: dict) -> np.ndarray:
    """Level index per row; missing / unseen levels -> NaN (learned default)."""
    return np.fromiter((cmap.get(k, np.nan) for k in skeys), np.float64, len(skeys))


def _level_order(X, j, keys) -> list:
    """Level order for codes: the pandas category order if any, else numeric
    order when every level is a number, else string order (keys as str)."""
    if hasattr(X, "iloc"):
        dt = X.iloc[:, j].dtype
        if str(dt) == "category":
            return [str(c) for c in dt.categories]
    levels = {k for k in keys if not (isinstance(k, str) and k == _MISSING)}
    try:
        return [str(v) for v in sorted(levels, key=float)]
    except (TypeError, ValueError):
        return sorted(str(v) for v in levels)


def numeric_dtype(dt) -> bool:
    return getattr(dt, "kind", "O") in "biuf"


def find_categorical(X, spec) -> list[int]:
    """Column indices to encode. spec: None (none), "auto" (non-numeric
    DataFrame columns, or columns of an object array that are not numbers),
    or a list of column indices / names."""
    if spec is None:
        return []
    n_cols = X.shape[1]
    if isinstance(spec, str) and spec == "auto":
        if hasattr(X, "dtypes"):
            return [j for j, dt in enumerate(X.dtypes) if not numeric_dtype(dt)]
        A = np.asarray(X)
        if A.dtype.kind in "biuf":
            return []
        cats = []
        for j in range(n_cols):
            try:
                np.asarray(A[:, j], dtype=np.float64)
            except (TypeError, ValueError):
                cats.append(j)
        return cats
    names = [str(c) for c in X.columns] if hasattr(X, "columns") else None
    out = []
    for s in (spec if isinstance(spec, (list, tuple, np.ndarray)) else [spec]):
        if isinstance(s, (int, np.integer)) and not isinstance(s, bool):
            if not -n_cols <= s < n_cols:
                raise ValueError(f"categorical_features: column {s} out of range")
            out.append(int(s) % n_cols)
        else:
            if names is None or str(s) not in names:
                raise ValueError(f"categorical_features: unknown column {s!r}")
            out.append(names.index(str(s)))
    return sorted(set(out))


class CategoricalEncoder:
    """Fitted encoding of the categorical columns (see module docstring)."""

    def __init__(self, cat_cols: Sequence[int], n_cols: int, smoothing: float = 10.0,
                 n_folds: int = 5, random_state: int = 0, max_code_levels: Optional[int] = None,
                 pairs=False):
        self.max_code_levels = CODES_MAX_LEVELS if max_code_levels is None else max_code_levels
        # pairs: False / True (<= PAIRS_DEFAULT_MAX_COLS columns) / int (max columns)
        self.pairs_max_cols = (0 if pairs is False or pairs is None else
                               PAIRS_DEFAULT_MAX_COLS if pairs is True else int(pairs))
        self.cat_cols = list(cat_cols)
        self.n_cols = n_cols
        self.smoothing = float(smoothing)
        self.n_folds = n_folds
        self.random_state = random_state

    # targets: [N, T] (T = 1, or K one-hot columns for multiclass)
    def _targets(self, y, n_classes):
        if n_classes:
            T = np.zeros((len(y), n_classes))
            T[np.arange(len(y)), y.astype(np.int64)] = 1.0
            return T
        return y.astype(np.float64)[:, None]

    def fit_transform(self, X, y, sample_weight=None, n_classes: Optional[int] = None) -> np.ndarray:
        N = X.shape[0]
        w = np.ones(N) if sample_weight is None else np.asarray(sample_weight, np.float64)
        T = self._targets(np.asarray(y), n_classes)
        self.prior_ = (w[:, None] * T).sum(0) / max(w.sum(), 1e-12)
        self.n_targets_ = T.shape[1]
        self.num_cols_ = [j for j in range(self.n_cols) if j not in set(self.cat_cols)]
        # balanced folds from their own stream (a stream shared with the data
        # generator, e.g. default_rng(0) in both, could align folds with categories)
        fold = np.random.default_rng((self.random_state, 0x5EED)).permutation(N) % self.n_folds
        a = self.smoothing
        self.tables_ = []
        enc_cols = []
        # sources: single columns, then (optionally) pairs of columns
        single_keys = {j: _keys(_column(X, j)) for j in self.cat_cols}
        pool = self.cat_cols
        self.pairs_ = ([(i, k) for n_, i in enumerate(pool) for k in pool[n_ + 1:]]
                       if 2 <= len(pool) <= self.pairs_max_cols else [])
        for j in self.cat_cols + self.pairs_:
            pair = isinstance(j, tuple)
            if pair:
                skeys = _pair_keys(single_keys[j[0]].astype(str), single_keys[j[1]].astype(str))
            else:
                keys = single_keys[j]
                skeys = keys.astype(str)
            cats, codes = np.unique(skeys, return_inverse=True)  # str: mixed types ok
            C = len(cats)
            n_levels = C - int(_MISSING in set(cats))
            if not pair and n_levels <= self.max_code_levels:      # few levels: ordinal codes
                order = _level_order(X, j, keys)
                cmap = {k: i for i, k in enumerate(order)}
                self.tables_.append(dict(mode="codes", cats=cmap, width=1))
                enc_cols.append(_codes(skeys, cmap)[:, None])
                continue
            # per-(fold, category) weighted sums of the targets and counts
            S = np.zeros((self.n_folds, C, self.n_targets_))
            W = np.zeros((self.n_folds, C))
            np.add.at(W, (fold, codes), w)
            for t in range(self.n_targets_):
                np.add.at(S[:, :, t], (fold, codes), w * T[:, t])
            St, Wt = S.sum(0), W.sum(0)
            # out-of-fold statistics for the training rows
            So = St[None] - S                          # [folds, C, T]
            Wo = (Wt[None] - W)[:, :, None]
            ts_oof = (So + a * self.prior_) / (Wo + a)
            ts_rows = ts_oof[fold, codes]              # [N, T]
            freq_rows = (np.bincount(codes, minlength=C) / N)[codes]
            full = (St + a * self.prior_) / (Wt[:, None] + a)
            self.tables_.append(dict(mode="target", cats={c: i for i, c in enumerate(cats)}, ts=full,
                                     freq=np.bincount(codes, minlength=C) / N,
                                     width=self.n_targets_ + 1))
            enc_cols.append(np.column_stack([ts_rows, freq_rows]))
        return self._assemble(X, enc_cols)

    def transform(self, X) -> np.ndarray:
        enc_cols = []
        single = {j: _keys(_column(X, j)).astype(str) for j in self.cat_cols}
        for j, tab in zip(self.cat_cols + getattr(self, "pairs_", []), self.tables_):
            keys = _pair_keys(single[j[0]], single[j[1]]) if isinstance(j, tuple) else single[j]
            if tab["mode"] == "codes":
                enc_cols.append(_codes(keys, tab["cats"])[:, None])
                continue
            idx = np.fromiter((tab["cats"].get(k, -1) for k in keys), np.int64, len(keys))
            seen = idx >= 0
            ts = np.tile(self.prior_, (len(keys), 1))
            ts[seen] = tab["ts"][idx[seen]]
            freq = np.zeros(len(keys))
            freq[seen] = tab["freq"][idx[seen]]
            enc_cols.append(np.column_stack([ts, freq]))
        return self._assemble(X, enc_cols)

    def _assemble(self, X, enc_cols) -> np.ndarray:
        if hasattr(X, "iloc"):
            num = X.iloc[:, self.num_cols_]
            num = num.to_numpy(dtype=np.float64, na_value=np.nan) if num.shape[1] else np.empty((len(X), 0))
        else:
            A = np.asarray(X, dtype=object) if self.num_cols_ else None
            num = (np.asarray(A[:, self.num_cols_], dtype=np.float64) if A is not None
                   else np.empty((X.shape[0], 0)))
        return np.column_stack([num] + enc_cols) if enc_cols else num

    def importance_to_columns(self, imp: np.ndarray) -> np.ndarray:
        """Importance per encoded column -> per original column (a pair's
        share is split evenly between its two columns)."""
        out = np.zeros(self.n_cols)
        pos = 0
        for j in self.num_cols_:
            out[j] += imp[pos]; pos += 1
        for j, tab in zip(self.cat_cols + getattr(self, "pairs_", []), self.tables_):
            v = imp[pos:pos + tab["width"]].sum(); pos += tab["width"]
            if isinstance(j, tuple):
                out[j[0]] += v / 2; out[j[1]] += v / 2
            else:
                out[j] += v
        return out
