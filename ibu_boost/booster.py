"""
ScreeningBooster — gradient boosting over ScreeningTree or ObliviousTree.

Each round:
  1. Compute g, h from objective loss
  2. Fit base learner on (X, g, h) using fit_gradients()
  3. y_pred += learning_rate × tree.predict(X)

Supported objectives:
  "regression"  MSE: g = y_pred − y,  h = 1
  "binary"      Log-loss: g = sigmoid(y_pred) − y,  h = p(1−p)
                Predictions in log-odds space; predict_proba() returns sigmoid.
  "multiclass"  Softmax cross-entropy over K classes (y = 0..K-1): one tree
                per class per round, g_k = p_k − [y = k], h_k = p_k(1−p_k).
                predict() returns [n, K] raw scores, predict_proba() softmax.

Supported tree types:
  "non_oblivious"  ScreeningTree (M1/M2 default, per-node independent screening)
  "oblivious"      ObliviousTree (M3, per-level aggregated screening, CatBoost-style)

The Binner is fitted once on the full training set and reused every round.
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from .binning import Binner
from .categorical import CategoricalEncoder, find_categorical
from .diagnostics import ScreeningDiagnostics
from .oblivious_tree import ObliviousTree
from .screening_split import ScreeningParams
from .tree import ScreeningTree


def _as_matrix(X, feature_names=None, what="X"):
    """X (NumPy array, pandas DataFrame or anything array-like) -> float64
    [N, F] matrix and its column names (None if X has none).

    DataFrames: numeric, bool and nullable (pd.NA -> NaN) columns are
    accepted; other dtypes raise TypeError. If feature_names is given (the
    names seen in fit), a DataFrame must have exactly these columns in this
    order."""
    names = None
    if hasattr(X, "columns") and hasattr(X, "dtypes"):          # pandas DataFrame
        names = np.asarray([str(c) for c in X.columns], dtype=object)
        bad = [str(c) for c, dt in zip(X.columns, X.dtypes)
               if not (getattr(dt, "kind", "O") in "biuf" or str(dt).lower() in
                       ("boolean", "int8", "int16", "int32", "int64", "uint8", "uint16",
                        "uint32", "uint64", "float32", "float64"))]
        if bad:
            raise TypeError(
                f"{what}: columns {bad[:5]} are not numeric; pass categorical_features="
                "'auto' (default) or a list of columns to encode them")
        if feature_names is not None and (
                len(names) != len(feature_names) or (names != feature_names).any()):
            raise ValueError(
                f"{what}: feature names differ from those seen in fit "
                f"(fit: {list(feature_names)[:5]}..., got: {list(names)[:5]}...)")
        X = X.to_numpy(dtype=np.float64, na_value=np.nan)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"{what} must be 2-dimensional, got shape {X.shape}")
    if np.isinf(X).any():
        raise ValueError(f"{what} contains infinity (NaN is fine: it is treated as missing)")
    return X, names


def _softmax(z: np.ndarray) -> np.ndarray:
    """Row-wise softmax of [n, K] scores (float64)."""
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(x.astype(np.float64), -500.0, 500.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


class ScreeningBooster:
    """Gradient boosting regression/classification using ScreeningTree or
    ObliviousTree as the base learner.

    Defaults (v0.7.0, "tuning-free")
    --------------------------------
    With no arguments the booster uses a preset chosen on half of a
    35-dataset tabular benchmark and validated on the other half
    (benchmarks/REPORT_tabular.md): 1000 leaf-wise trees of up to 63 leaves,
    learning rate 0.03, chi2 screening threshold c = 4, James-Stein
    shrinkage k = 4, row / column subsampling 0.8. On the held-out datasets
    it ranks first among library defaults (CatBoost, LightGBM, XGBoost) and
    is statistically indistinguishable from a 20-config tuned LightGBM.
    Without early stopping the screening threshold is what keeps 1000
    rounds from overfitting. Parameters left as None resolve to this preset
    for tree_type="non_oblivious" and to the pre-0.7 values (depth-wise,
    depth 6, c = 2, no shrinkage / subsampling) for tree_type="oblivious".

    Parameters
    ----------
    n_estimators : int
        Number of boosting rounds (default 1000).
    learning_rate : float
        Shrinkage applied to each tree's output (default 0.03).
    max_depth : int or None
        Max depth per tree (None: 64 for leaf-wise growth, else 6).
    min_samples_leaf : int
        Min samples per leaf.
    num_bins : int
        Max quantile bins per feature.
    params : ScreeningParams or None
        Screening scalars shared across all trees.
    tree_type : {"non_oblivious", "oblivious"}
        Base learner type.
    objective : {"regression", "binary", "multiclass"}
        Loss function. "multiclass" expects y in 0..K-1 and grows K trees
        per round (``trees_`` holds them round by round, class k of round i
        at index i * K + k).
    device : {"cpu", "cuda"}
        "cuda" routes histogram building and screening through Triton kernels;
        requires torch + triton installed and a CUDA-capable GPU.
    categorical_features : "auto", None or list
        Columns to treat as categorical, encoded as out-of-fold target
        statistics + frequency (see ibu_boost.categorical). "auto" (default):
        the non-numeric columns of a DataFrame (category / object / string)
        or of an object array; a list of column indices or names; None: no
        encoding (non-numeric input is an error).
    categorical_pairs : bool or int
        Also encode every pair of categorical columns as a categorical column
        (target statistics), if there are at most 10 (or the given number of)
        categorical columns. Helps when interactions between ID-like columns
        matter; off by default (no gain on most benchmark datasets).
    n_jobs : int or None
        CPU threads for leaf-wise growth with numba. The model does not
        depend on it. None (default): chosen per fit from features x bins
        (1, 4 or 8 threads); -1: all cores; k: k threads.

    Learned threshold (params="auto")
    ---------------------------------
    The screening threshold only decides *whether* a node splits, never
    *which* split it takes, so a tree grown with threshold c equals the tree
    grown with no threshold and then pruned at every split whose gain is
    below c. With params="auto" each round grows the unthresholded tree
    (chi2 mode) and evaluates every c in ``auto_grid`` on a validation set by
    pruning (cheap: no regrowth). The per-round best c* is noisy, and acting
    on it greedily stalls training (once a tree is rejected, the next round
    regrows the same tree and rejects it again). The threshold actually used
    is the median of c* over the last ``auto_window`` rounds (padded with
    the default c = 2 at the start): robust to occasional noisy picks — a
    mean, even in log space, is dragged up by a single "reject everything"
    pick — yet it rises to reject everything once that is the consistent
    verdict (validation-based early stopping). Thresholds used are in
    ``thresholds_``, per-round picks in ``best_thresholds_``. Validation
    data: ``eval_set`` passed to fit(), else a random ``validation_fraction``
    of the training data.

    Early stopping
    --------------
    With ``early_stopping_rounds=k`` and an ``eval_set`` (or params="auto"),
    training stops once the validation loss has not improved for k rounds
    and the ensemble is truncated to the best round (``best_iteration_``,
    0-based; ``eval_loss_`` holds the per-round validation loss).
    """

    # 1e4 ~ "reject everything" (collapses a tree to its root on any data size
    # where a single split explains < 1e4 / n of the variance).
    AUTO_GRID = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 1e4)

    def __init__(
        self,
        n_estimators: int = 1000,
        learning_rate: float = 0.03,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 20,
        num_bins: int = 255,
        params=None,   # ScreeningParams | None (default) | "auto"
        tree_type: Literal["non_oblivious", "oblivious"] = "non_oblivious",
        objective: Literal["regression", "binary", "multiclass"] = "regression",
        device: str = "cpu",
        auto_grid: Optional[tuple] = None,
        validation_fraction: float = 0.2,
        random_state: int = 0,
        auto_window: int = 10,
        early_stopping_rounds: Optional[int] = None,
        growth: Optional[Literal["depthwise", "leafwise"]] = None,
        max_leaves: int = 63,
        shrinkage: Optional[float] = None,
        subsample: Optional[float] = None,
        colsample_bytree: Optional[float] = None,
        n_jobs: Optional[int] = None,
        categorical_features="auto",
        categorical_pairs=False,
    ):
        # None -> the v0.7 tuning-free preset for ordinary trees, pre-0.7 values for oblivious
        preset = tree_type == "non_oblivious"
        if growth is None:
            growth = "leafwise" if preset else "depthwise"
        if max_depth is None:
            max_depth = 64 if growth == "leafwise" else 6
        if shrinkage is None:
            shrinkage = 4.0 if preset else 0.0
        if subsample is None:
            subsample = 0.8 if preset else 1.0
        if colsample_bytree is None:
            colsample_bytree = 0.8 if preset else 1.0
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.categorical_features = categorical_features
        self.categorical_pairs = categorical_pairs
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.num_bins = num_bins
        self.tree_type = tree_type
        self.objective = objective
        self.device = device

        # Boosting default (v0.2.0): chi2 screening with threshold c = 2 on the
        # standardised raw gain. The threshold scales with node size (required
        # explained fraction ~ c / n), so one value transfers across dataset
        # sizes: ~3% lower loss than no screening on small noisy data and
        # neutral on full California / Adult. The previous default (fraction
        # threshold t≈3.4e-4) was a no-op on small data and rejected useful
        # splits on large data. See benchmarks/REPORT_screening_value.md.
        self.auto_threshold = isinstance(params, str) and params == "auto"
        if isinstance(params, str) and not self.auto_threshold:
            raise ValueError(f"params must be ScreeningParams, None or 'auto', got {params!r}")
        if self.auto_threshold:
            # grow without a threshold; each round is pruned to the chosen c
            params = ScreeningParams.from_threshold(0.0, gain_mode="chi2", lam=1.0)
        elif params is None:
            # v0.7: c = 4 with the tuning-free preset (1000 rounds, no early stopping)
            params = ScreeningParams.from_threshold(4.0 if preset else 2.0, gain_mode="chi2", lam=1.0)
        self.params = params
        self.auto_grid = tuple(auto_grid) if auto_grid is not None else self.AUTO_GRID
        self.validation_fraction = validation_fraction
        self.auto_window = auto_window
        self.early_stopping_rounds = early_stopping_rounds
        self.growth = growth
        self.max_leaves = max_leaves
        self.shrinkage = shrinkage
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        if (subsample < 1.0 or colsample_bytree < 1.0) and tree_type != "non_oblivious":
            raise ValueError("subsample / colsample_bytree require tree_type='non_oblivious'")
        if growth == "leafwise" and tree_type != "non_oblivious":
            raise ValueError("growth='leafwise' requires tree_type='non_oblivious'")
        self.random_state = random_state
        self.thresholds_: list[float] = []
        self.eval_loss_: list[float] = []

        self.trees_: list = []
        self.base_score_: float = 0.0
        self.round_diagnostics_: list[ScreeningDiagnostics] = []
        self._binner: Optional[Binner] = None

    # ------------------------------------------------------------------ #
    # Fit                                                                  #
    # ------------------------------------------------------------------ #

    def fit(self, X: np.ndarray, y: np.ndarray, eval_set=None,
            sample_weight=None) -> "ScreeningBooster":
        """eval_set: optional (X_val, y_val) for early stopping and
        params="auto" (its loss is unweighted).

        sample_weight: optional non-negative per-row weights. Gradients and
        hessians are multiplied by them (as in XGBoost / LightGBM), and the
        initial score is the weighted mean / class prior. min_samples_leaf
        still counts rows; bins are fitted on the rows with positive weight."""
        self._cat_encoder = None
        cat_cols = find_categorical(X, self.categorical_features) if X is not None else []
        if cat_cols:
            names = (np.asarray([str(c) for c in X.columns], dtype=object)
                     if hasattr(X, "columns") else None)
            n_in = X.shape[1]
            y_enc = np.asarray(y, dtype=np.float32).ravel()
            K_enc = None
            if self.objective == "multiclass":
                K_enc = int(np.nanmax(y_enc)) + 1 if len(y_enc) and (y_enc >= 0).all() and \
                    (y_enc == np.round(y_enc)).all() else None
                if K_enc is None:
                    raise ValueError("multiclass: y must hold class indices 0..K-1")
            enc = CategoricalEncoder(cat_cols, n_in, random_state=self.random_state,
                                     pairs=self.categorical_pairs)
            X = enc.fit_transform(X, y_enc, sample_weight, K_enc)
            self._cat_encoder = enc
            self.feature_names_in_, self.n_features_in_ = names, n_in
        else:
            X, self.feature_names_in_ = _as_matrix(X)
            self.n_features_in_ = X.shape[1]
        self._n_internal = X.shape[1]
        y = np.asarray(y, dtype=np.float32).ravel()
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinity")
        w = None
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            if w.ndim == 0:
                w = np.full(len(y), float(w))
            w = w.ravel()
            if len(w) != len(y):
                raise ValueError(f"sample_weight has {len(w)} entries but X has {len(y)} rows")
            if not np.isfinite(w).all() or (w < 0).any():
                raise ValueError("sample_weight must be finite and non-negative")
            if w.sum() <= 0:
                raise ValueError("sample_weight sums to zero")

        X_val = y_val = None
        if eval_set is not None:
            X_val = self._check_X(eval_set[0], "eval_set X")
            y_val = np.asarray(eval_set[1], dtype=np.float32)
        elif self.auto_threshold:
            perm = np.random.default_rng(self.random_state).permutation(len(X))
            n_val = max(1, int(round(self.validation_fraction * len(X))))
            vi, ti = perm[:n_val], perm[n_val:]
            X_val, y_val, X, y = X[vi], y[vi], X[ti], y[ti]
            if w is not None:
                w = w[ti]

        K = 1
        if self.objective == "regression":
            self.base_score_ = float(np.average(y, weights=w))
            y_pred = np.full(len(y), self.base_score_, dtype=np.float32)
        elif self.objective == "binary":
            p_mean = float(np.clip(np.average(y, weights=w), 1e-6, 1 - 1e-6))
            self.base_score_ = float(np.log(p_mean / (1.0 - p_mean)))
            y_pred = np.full(len(y), self.base_score_, dtype=np.float32)
        elif self.objective == "multiclass":
            if (y < 0).any() or (y != np.round(y)).any():
                raise ValueError("multiclass: y must hold class indices 0..K-1")
            K = int(y.max()) + 1
            if K < 2:
                raise ValueError("multiclass needs at least two classes")
            if self.auto_threshold:
                raise NotImplementedError("params='auto' is not supported with objective='multiclass'")
            if self.device == "cuda" and self.tree_type == "non_oblivious":
                raise NotImplementedError("objective='multiclass' runs on device='cpu' for ordinary trees")
            cnt = np.bincount(y.astype(np.int64), weights=w, minlength=K)
            prior = np.clip(cnt / cnt.sum(), 1e-6, None)
            logp = np.log(prior)
            self.base_score_ = (logp - logp.mean()).astype(np.float64)
            y_pred = np.tile(self.base_score_.astype(np.float32), (len(y), 1))
            if y_val is not None and ((y_val < 0) | (y_val >= K) | (y_val != np.round(y_val))).any():
                raise ValueError("multiclass: eval_set y must hold class indices 0..K-1")
        else:
            raise ValueError(f"Unknown objective: {self.objective!r}")
        self.n_classes_ = K if self.objective == "multiclass" else None

        # Fit binner and bin X once; reuse every round.
        self._binner = Binner(self.num_bins)
        self._binner.fit(X if (w is None or (w > 0).all()) else X[w > 0])
        w32 = None if w is None else w.astype(np.float32)
        X_binned = self._binner.transform(X).astype(np.int32)

        # For CUDA: pre-load X_binned to GPU once; reuse across all rounds.
        X_gpu = None
        if self.device == "cuda":
            import torch
            X_gpu = torch.from_numpy(X_binned).cuda()

        self.trees_ = []
        self.round_diagnostics_ = []
        self.thresholds_ = []
        self.eval_loss_ = []
        if X_val is not None:
            val_pred = (np.full(len(y_val), self.base_score_, dtype=np.float32) if K == 1 else
                        np.tile(self.base_score_.astype(np.float32), (len(y_val), 1)))
        if self.auto_threshold:
            self.best_thresholds_ = []
        es = self.early_stopping_rounds if X_val is not None else None
        rng_sub = np.random.default_rng(self.random_state)
        best_loss, self.best_iteration_ = np.inf, None

        # CUDA + non-oblivious: predictions, gradients and row routing stay on
        # the GPU for the whole fit (no per-round host round trip).
        gpu_loop = self.device == "cuda" and self.tree_type == "non_oblivious"
        if gpu_loop:
            import torch
            y_t = torch.from_numpy(y).cuda()
            if w is not None:
                w_t = torch.from_numpy(w.astype(np.float32)).cuda()
            y_pred_t = torch.from_numpy(y_pred).cuda()

        # CPU leaf-wise growth with numba: trees read rows / columns of the
        # full binned matrix directly (no per-round subsample copies)
        from . import tree as _tree_mod
        from . import _numba_kernels as _nbk
        fast = (self.device == "cpu" and self.tree_type == "non_oblivious"
                and self.growth == "leafwise" and _nbk.AVAILABLE and _tree_mod.USE_NUMBA
                and _tree_mod.USE_COMPILED_GROWER)
        if fast:
            X_binned = np.ascontiguousarray(X_binned, dtype=np.int32)
            ctx = dict(B=self._binner.max_bins(), any_missing=bool((X_binned < 0).any()), Xt=None)
            all_cols = np.arange(X_binned.shape[1])
            all_rows = np.arange(X_binned.shape[0])

        for _ in range(self.n_estimators):
            g_gpu = h_gpu = None
            if gpu_loop:
                G = H = None
                g_gpu, h_gpu = self._gradients_torch(y_t, y_pred_t)
                if w is not None:
                    g_gpu = g_gpu * w_t; h_gpu = h_gpu * w_t
            else:
                G, H = self._gradients(y, y_pred)       # [N], or [K, N] for multiclass
                if w is not None:
                    G = (G * w32).astype(np.float32); H = (H * w32).astype(np.float32)

            # one row / column draw per round, shared by the round's K trees
            rows, cols = self._draw_subsample(rng_sub, *X_binned.shape)
            for k in range(K):
                g = G if (K == 1 or G is None) else G[k]
                h = H if (K == 1 or H is None) else H[k]
                if self.device == "cuda" and not gpu_loop:   # oblivious: upload g/h once per tree
                    import torch
                    g_gpu = torch.from_numpy(g).cuda()
                    h_gpu = torch.from_numpy(h).cuda()
                yp = y_pred if K == 1 else y_pred[:, k]

                tree = self._make_tree()
                if fast:
                    tree.fit_compiled(X_binned, g, h, all_rows if rows is None else rows,
                                      all_cols if cols is None else cols, self._binner, ctx)
                elif rows is None and cols is None:
                    tree.fit_gradients(
                        X, g, h,
                        binner=self._binner,
                        X_binned=X_binned,
                        X_gpu=X_gpu,
                        g_gpu=g_gpu,
                        h_gpu=h_gpu,
                    )
                else:
                    r_ = slice(None) if rows is None else rows
                    c_ = slice(None) if cols is None else cols
                    Xb_s = X_binned[r_][:, c_]
                    Xg_s = gs = hs = None
                    if self.device == "cuda":
                        import torch
                        rt = torch.arange(len(X_binned), device="cuda") if rows is None else torch.from_numpy(rows).cuda()
                        ct = torch.arange(X_binned.shape[1], device="cuda") if cols is None else torch.from_numpy(cols).cuda()
                        Xg_s = X_gpu[rt][:, ct].contiguous()
                        gs, hs = g_gpu[rt].contiguous(), h_gpu[rt].contiguous()
                    tree.fit_gradients(
                        None, None if g is None else g[r_], None if h is None else h[r_],
                        binner=self._binner, X_binned=np.ascontiguousarray(Xb_s),
                        X_gpu=Xg_s, g_gpu=gs, h_gpu=hs, feature_map=cols,
                    )

                if self.auto_threshold:
                    val_pred = self._choose_and_prune(tree, X_val, y_val, val_pred)
                elif X_val is not None:
                    upd_v = self.learning_rate * tree.predict(X_val)
                    if K == 1:
                        val_pred = (val_pred + upd_v).astype(np.float32)
                    else:
                        val_pred[:, k] = (val_pred[:, k] + upd_v).astype(np.float32)

                self.trees_.append(tree)
                self.round_diagnostics_.append(tree.diagnostics)
                # Training-set predictions come from the routing done during fit
                # (no per-round re-traversal of X).
                if fast:
                    yp = (yp + self.learning_rate * tree.full_train_predictions(X_binned)
                          ).astype(np.float32)
                elif rows is not None or cols is not None:     # tree saw a subsample
                    upd = self.learning_rate * tree.predict_binned(X_binned)
                    if gpu_loop:
                        y_pred_t += torch.from_numpy(upd.astype(np.float32)).cuda()
                    else:
                        yp = (yp + upd).astype(np.float32)
                elif gpu_loop:
                    y_pred_t += self.learning_rate * tree.train_predictions_gpu()
                else:
                    yp = yp + self.learning_rate * tree.train_predictions(len(y))
                if K == 1:
                    y_pred = yp
                else:
                    y_pred[:, k] = yp
                tree.release_train_state()

            if X_val is not None and not self.auto_threshold:
                self.eval_loss_.append(self._loss(y_val, val_pred))

            if es is not None:
                it = len(self.trees_) // K - 1
                if self.eval_loss_[-1] < best_loss - 1e-12:
                    best_loss, self.best_iteration_ = self.eval_loss_[-1], it
                elif it - self.best_iteration_ >= es:
                    break

        if es is not None and self.best_iteration_ is not None:
            keep = (self.best_iteration_ + 1) * K
            self.trees_ = self.trees_[:keep]
            self.round_diagnostics_ = self.round_diagnostics_[:keep]

        return self

    def _loss(self, y: np.ndarray, raw: np.ndarray) -> float:
        if self.objective == "regression":
            return float(np.mean((y - raw) ** 2))
        if self.objective == "multiclass":
            z = raw.astype(np.float64)
            z = z - z.max(axis=1, keepdims=True)
            lse = np.log(np.exp(z).sum(axis=1))
            return float(np.mean(lse - z[np.arange(len(y)), y.astype(np.int64)]))
        p = np.clip(_sigmoid(raw).astype(np.float64), 1e-7, 1 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def _choose_and_prune(self, tree, X_val, y_val, val_pred):
        """Find this round's best threshold c* on the validation set (ties ->
        larger c, the simpler tree), update the smoothed threshold, prune the
        tree at it and return the updated validation predictions."""
        best_c, best_loss = None, np.inf
        for c in sorted(self.auto_grid, reverse=True):
            loss = self._loss(y_val, val_pred + self.learning_rate * tree.predict(X_val, prune_below=c))
            if loss < best_loss - 1e-12:
                best_c, best_loss = c, loss
        self.best_thresholds_.append(float(best_c))
        recent = self.best_thresholds_[-self.auto_window:]
        recent = [2.0] * (self.auto_window - len(recent)) + recent   # default prior
        c = float(np.median(recent))
        tree.prune(c)
        new_pred = (val_pred + self.learning_rate * tree.predict(X_val)).astype(np.float32)
        self.thresholds_.append(c)
        self.eval_loss_.append(self._loss(y_val, new_pred))
        return new_pred

    def _gradients(
        self, y: np.ndarray, y_pred: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.objective == "regression":
            g = y_pred - y
            h = np.ones_like(y)
        elif self.objective == "binary":
            p = _sigmoid(y_pred)
            g = (p - y).astype(np.float32)
            h = (p * (1.0 - p)).astype(np.float32)
            h = np.clip(h, 1e-6, None)  # avoid h=0 when p→0 or p→1
        elif self.objective == "multiclass":    # [K, N] (rows contiguous per class)
            p = _softmax(y_pred).T
            g = p.copy()
            g[y.astype(np.int64), np.arange(len(y))] -= 1.0
            h = np.clip(p * (1.0 - p), 1e-6, None)
            return np.ascontiguousarray(g, np.float32), np.ascontiguousarray(h, np.float32)
        return g, h

    def _draw_subsample(self, rng, n, f):
        """Per-tree row / column subsets (sorted index arrays, or None)."""
        rows = cols = None
        if self.subsample < 1.0:
            pick = rng.choice(n, max(1, int(round(self.subsample * n))), replace=False)
            mask = np.zeros(n, bool)
            mask[pick] = True
            rows = np.flatnonzero(mask)         # == np.sort(pick), without the sort
        if self.colsample_bytree < 1.0:
            cols = np.sort(rng.choice(f, max(1, int(round(self.colsample_bytree * f))), replace=False))
        return rows, cols

    def _gradients_torch(self, y, y_pred):
        """_gradients on CUDA tensors (same formulas, float64 internally)."""
        import torch
        if self.objective == "regression":
            return (y_pred - y).float(), torch.ones_like(y)
        p = torch.sigmoid(y_pred.double().clamp(-500.0, 500.0)).float()
        g = (p - y).float()
        h = (p.double() * (1.0 - p.double())).float().clamp_min(1e-6)
        return g, h

    def _make_tree(self):
        if self.tree_type == "non_oblivious":
            return ScreeningTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                num_bins=self.num_bins,
                params=self.params,
                device=self.device,
                growth=self.growth,
                max_leaves=self.max_leaves,
                shrinkage=self.shrinkage,
                n_jobs=self.n_jobs,
            )
        elif self.tree_type == "oblivious":
            return ObliviousTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                num_bins=self.num_bins,
                params=self.params,
                screening_mode="per_level",
                device=self.device,
            )
        else:
            raise ValueError(f"Unknown tree_type: {self.tree_type!r}")

    # ------------------------------------------------------------------ #
    # Predict                                                              #
    # ------------------------------------------------------------------ #

    def _check_X(self, X, what="X") -> np.ndarray:
        """X at predict time: same columns (and names, for DataFrames) as in fit."""
        enc = getattr(self, "_cat_encoder", None)
        if enc is not None:
            names = getattr(self, "feature_names_in_", None)
            if hasattr(X, "columns") and names is not None:
                got = np.asarray([str(c) for c in X.columns], dtype=object)
                if len(got) != len(names) or (got != names).any():
                    raise ValueError(f"{what}: feature names differ from those seen in fit")
            if np.ndim(X) != 2 or X.shape[1] != self.n_features_in_:
                raise ValueError(f"{what} must have {self.n_features_in_} columns")
            return enc.transform(X)
        X, _ = _as_matrix(X, getattr(self, "feature_names_in_", None), what)
        nf = getattr(self, "n_features_in_", None)
        if nf is not None and X.shape[1] != nf:
            raise ValueError(f"{what} has {X.shape[1]} features, but the model was fitted with {nf}")
        return X

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return raw scores (log-odds for binary, values for regression)."""
        X = self._check_X(X)
        K = getattr(self, "n_classes_", None)
        if K:
            preds = np.tile(np.asarray(self.base_score_, np.float32), (len(X), 1))
            for i, tree in enumerate(self.trees_):
                k = i % K
                preds[:, k] = (preds[:, k] + self.learning_rate * tree.predict(X)).astype(np.float32)
            return preds
        preds = np.full(len(X), self.base_score_, dtype=np.float32)
        for tree in self.trees_:
            preds = preds + self.learning_rate * tree.predict(X)
        return preds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities: P(y = 1) [n] for binary, softmax [n, K] for
        multiclass."""
        if self.objective == "multiclass":
            return _softmax(self.predict(X))
        assert self.objective == "binary", "predict_proba requires a classification objective"
        return _sigmoid(self.predict(X))

    # ------------------------------------------------------------------ #
    # Diagnostics helpers                                                  #
    # ------------------------------------------------------------------ #

    def save(self, path) -> None:
        """Write the fitted model to ``path`` (load with ibu_boost.load).
        The file is a pickle: only load files you trust."""
        from .persistence import save
        save(self, path)

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Per-feature importance over all trees, shape (n_features_in_,).

        "gain": total screened split gain (the standardised gain the
        screening threshold is applied to, i.e. in units of the node's
        gradient variance); "split": number of splits on the feature."""
        if importance_type not in ("gain", "split"):
            raise ValueError(f"importance_type must be 'gain' or 'split', got {importance_type!r}")
        if not self.trees_:
            raise ValueError("the model is not fitted")
        F = getattr(self, "_n_internal", self.n_features_in_)
        imp = np.zeros(F)
        for tree in self.trees_:
            f, g = tree.split_stats()
            imp += np.bincount(f, g if importance_type == "gain" else None, minlength=F)[:F]
        enc = getattr(self, "_cat_encoder", None)
        if enc is not None:      # encoded columns -> the original column
            imp = enc.importance_to_columns(imp)
        return imp

    @property
    def feature_importances_(self) -> np.ndarray:
        """Total split gain per feature, normalised to sum to 1."""
        imp = self.feature_importance("gain")
        tot = imp.sum()
        return imp / tot if tot > 0 else imp

    def accept_rates(self) -> np.ndarray:
        """Root/level-0 accept_rate for each boosting round. Shape: (n_estimators,)."""
        rates = []
        for diag in self.round_diagnostics_:
            r = diag.root_accept_rate
            rates.append(r if r is not None else float("nan"))
        return np.array(rates, dtype=np.float32)

    def mean_accept_rate(self) -> float:
        rates = self.accept_rates()
        valid = rates[~np.isnan(rates)]
        return float(valid.mean()) if len(valid) > 0 else float("nan")
