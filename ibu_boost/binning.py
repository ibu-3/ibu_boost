"""
Feature binner for Screening Boosted Trees.

Features with at most `num_bins` distinct values get one bin per value (cut
points at midpoints between consecutive values). Higher-cardinality features
are split into at most `num_bins` equal-count bins over their distinct values
(``method="greedy"``, the default, LightGBM-style: a value frequent enough to
fill a bin gets its own, cuts sit between distinct values), or with plain
percentile cut points (``method="quantile"``, the pre-0.6 behaviour, which
loses bins when values repeat). Bins are stored as int32 indices in
[0, actual_bins-1].

NaN (missing) values are mapped to the sentinel MISSING_BIN = -1.
Down-stream code uses MISSING_BIN to separate missing samples for
XGBoost-style default-direction learning.

Thresholds are stored per-feature for use in predict() routing:
    X[:, f] <  bin_edges[f][best_bin + 1]  →  left child
(strict: a value equal to the edge is binned into best_bin + 1, i.e. right)
"""

from __future__ import annotations

import numpy as np

#: Sentinel value assigned to NaN entries in X_binned.
#: Must be negative so that valid bins (>= 0) can be distinguished easily.
MISSING_BIN: int = -1


def _greedy_cuts(valid: np.ndarray, max_bins: int) -> np.ndarray:
    """Equal-count cut points over *distinct* values (LightGBM-style).

    Percentile cuts collapse when a value repeats a lot (``np.unique`` of the
    percentiles), so a feature with heavy ties can end up with far fewer than
    ``max_bins`` bins.  Here a value whose count reaches the mean bin size gets
    a bin of its own and the remaining values share the remaining bins in
    equal-count groups; cuts sit at midpoints between consecutive distinct
    values.  Returns at most ``max_bins - 1`` sorted cut points.
    """
    vals, cnts = np.unique(valid, return_counts=True)
    n = cnts.sum()
    big = cnts >= n / max_bins
    rest = cnts * ~big
    excl = np.cumsum(rest) - rest            # non-big count strictly before each value
    seg = np.cumsum(big)                      # changes at every big value
    K = len(vals) + 1
    m = max(rest.sum() / max(max_bins - int(big.sum()), 1), 1.0)
    idx = np.arange(len(vals))
    while True:
        gid = np.where(big, -(idx + 1), seg * K + np.floor(excl / m))
        cut_after = gid[:-1] != gid[1:]
        if cut_after.sum() <= max_bins - 1:
            break
        m *= 1.05
    i = np.flatnonzero(cut_after)
    return (vals[i] + vals[i + 1]) / 2.0


class Binner:
    """Fit quantile bin edges on training data; transform to int32 bin indices.

    NaN inputs are assigned MISSING_BIN (=-1) and are excluded from
    quantile computation.

    Parameters
    ----------
    num_bins : int
        Maximum number of bins per feature (default 255, like LightGBM).
    """

    def __init__(self, num_bins: int = 255, method: str = "greedy"):
        if method not in ("greedy", "quantile"):
            raise ValueError(f"method must be 'greedy' or 'quantile', got {method!r}")
        self.num_bins = num_bins
        self.method = method
        self.bin_edges_: list[np.ndarray] = []  # per feature, shape (k+1,) for k bins
        self.n_features_: int = 0

    def fit(self, X: np.ndarray) -> "Binner":
        X = np.asarray(X, dtype=np.float64)
        N, F = X.shape
        self.n_features_ = F
        self.bin_edges_ = []
        # Interior quantiles only: k cut points → k + 1 bins.
        interior_q = np.linspace(0.0, 100.0, self.num_bins + 1)[1:-1]
        for f in range(F):
            col = X[:, f]
            valid = col[np.isfinite(col)]  # exclude NaN / Inf from quantile fit
            if len(valid) == 0:
                valid = np.array([0.0])
            uniq = np.unique(valid)
            lo, hi = uniq[0], uniq[-1]
            if len(uniq) <= self.num_bins:
                # Low cardinality: one bin per distinct value, cut at midpoints.
                # (Taking unique percentiles as edges would merge the top two
                # values into one bin and make binary features unsplittable.)
                cuts = (uniq[:-1] + uniq[1:]) / 2.0
            elif self.method == "quantile":
                cuts = np.unique(np.percentile(valid, interior_q))
                cuts = cuts[cuts > lo]  # a cut at the minimum would leave bin 0 empty
            else:
                cuts = _greedy_cuts(valid, self.num_bins)
            # edges = [lo, *cuts, hi]; bin b covers [edges[b], edges[b+1]),
            # matching searchsorted(cuts, x, side="right") in transform().
            edges = np.concatenate([[lo], cuts, [hi]])
            self.bin_edges_.append(edges.astype(np.float64))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        N, F = X.shape
        assert F == self.n_features_
        X_binned = np.empty((N, F), dtype=np.int32)
        for f in range(F):
            edges = self.bin_edges_[f]
            cuts = edges[1:-1]
            col = X[:, f]
            missing = ~np.isfinite(col)
            bins = np.searchsorted(cuts, col, side="right").astype(np.int32)
            bins[missing] = MISSING_BIN
            X_binned[:, f] = bins
        return X_binned

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def num_bins_per_feature(self) -> list[int]:
        """Actual number of bins for each feature (may be < num_bins for low-cardinality)."""
        return [len(e) - 1 for e in self.bin_edges_]

    def max_bins(self) -> int:
        return max(self.num_bins_per_feature())

    def thresholds(self, features: np.ndarray, bins: np.ndarray) -> np.ndarray:
        """Vectorised threshold(): right edge of each (feature, bin) pair."""
        E = getattr(self, "_edge_matrix", None)
        if E is None:
            width = max(len(e) for e in self.bin_edges_) + 1
            E = np.full((len(self.bin_edges_), width), np.inf)
            for f, e in enumerate(self.bin_edges_):
                E[f, :len(e)] = e
            self._edge_matrix = E
        return E[np.asarray(features, np.int64), np.asarray(bins, np.int64) + 1]

    def threshold(self, feature: int, bin_idx: int) -> float:
        """Right edge of the given bin — used as the split threshold in predict()."""
        edges = self.bin_edges_[feature]
        right_edge_idx = bin_idx + 1
        if right_edge_idx < len(edges):
            return float(edges[right_edge_idx])
        return float("inf")
