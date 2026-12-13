"""
Screening Boosted Trees — split scoring (NumPy reference).

The screening transform mirrors "Screening Is Enough" (Nakanishi 2026,
arXiv:2604.01178) but applied to GBDT split selection rather than attention:

  raw_gain  = G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G_total^2/(H_total+lam)
  norm_gain = raw_gain / max(H_total, 1)       # normalise by node size → O(1), N-invariant
  s         = 1 - exp(-norm_gain / tau)        # bounded "similarity" in [0, 1)
  rho       = max(1 - r * (1 - s), 0) ** 2    # Trim-and-Square (absolute screening)

  tau = exp(s_w) + eps           (learned scalar; analogue of the screening window)
  r   = exp(s_r) + 1             (learned scalar; 1/r is the acceptance width)

Normalising by H_total (= N_node for MSE where h_i=1) makes norm_gain O(1)
regardless of dataset size, so defaults transfer across tasks.  Analogue:
QK unit-normalisation in Multiscreen bounds similarity to [-1,1] so a fixed
threshold is meaningful.

A node selects argmax_{(feature, bin)} rho. If max(rho) == 0 the node is
**rejected** — no split is emitted, the node becomes a leaf. This is the GBDT
analogue of "no key is relevant" in Multiscreen: weak splits are removed
cleanly without an external min_gain_to_split heuristic, and the threshold is
itself learnable through s_r.

This module contains the pure-NumPy reference. The Triton-accelerated path
lives in `sbt.kernels.screening_split_triton` and is loaded lazily.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ScreeningParams:
    """Learned (or fixed) screening scalars and L2 regularizer.

    s_w, s_r are stored in log space exactly as in the Multiscreen paper:
        tau = exp(s_w) + eps
        r   = exp(s_r) + 1
    """

    # Defaults calibrated after H_total normalisation (gain is O(1), N-invariant):
    #   s_w=-2.0, s_r=0.0 → tau≈0.135, r=2.0 → root accept_rate ≈ 15%
    #   Stable across N=300..20640 (tested). Raise s_w to reject more aggressively;
    #   lower s_r (closer to 0) to accept more.
    s_w: float = -2.0     # log-scale gain temperature; tau = exp(s_w) + eps
    s_r: float = 0.0      # log-scale acceptance width; r = exp(s_r) + 1
    lam: float = 1.0      # L2 reg on hessian
    eps: float = 1e-6
    # What the screening threshold is applied to (gradients are standardised
    # per node in boosting mode):
    #   "fraction": raw_gain / H_total — fraction of the node's gradient
    #               variance explained; N-invariant (original design).
    #   "chi2":     raw_gain itself — ~chi^2_1 under the null for a single
    #               candidate, so a fixed threshold acts like a significance
    #               test whose required explained fraction shrinks as 1/n.
    gain_mode: str = "fraction"

    def __post_init__(self):
        if self.gain_mode not in ("fraction", "chi2"):
            raise ValueError(f"gain_mode must be 'fraction' or 'chi2', got {self.gain_mode!r}")

    def tau(self) -> float:
        return float(np.exp(self.s_w)) + self.eps

    def r(self) -> float:
        return float(np.exp(self.s_r)) + 1.0

    def log_r(self) -> float:
        """ln(r) = ln(1 + exp(s_r)), computed without overflow."""
        return float(np.logaddexp(0.0, self.s_r))

    def threshold(self) -> float:
        """Effective acceptance threshold t: a candidate is accepted iff its
        (normalised) gain exceeds t = tau * ln(r)."""
        return self.tau() * self.log_r()

    @classmethod
    def from_threshold(
        cls, t: float, gain_mode: str = "fraction", s_w: Optional[float] = None,
        lam: float = 1.0,
    ) -> "ScreeningParams":
        """Build params whose effective threshold is t. Only t affects the
        fitted model; s_w just fixes the (irrelevant) tau/r trade-off and
        defaults to ln(t), i.e. tau ≈ t and r ≈ e (well-conditioned)."""
        t = max(float(t), 1e-12)  # t = 0 -> accept every positive gain
        if s_w is None:
            s_w = float(np.log(t))
        tau = float(np.exp(s_w)) + 1e-6
        x = t / tau
        s_r = float(np.log(np.expm1(x))) if x < 30 else x  # ln(e^x - 1) ≈ x
        return cls(s_w=s_w, s_r=s_r, lam=lam, gain_mode=gain_mode)


#: How boosting gradients are normalised per node before split search.
#:   "weighted" (default): h' = h / mean(h); g' = g / s with
#:       s^2 = mean((g - mu h')^2 / h'),  mu = sum(g) / sum(h')
#:     No centring, so the split ranking equals XGBoost's gain ranking (λ
#:     rescaled by mean(h)); s makes the gain ~chi^2_1 under the null.
#:   "centered" (v0.1–v0.3): g' = (g - mean g) / std g. Unweighted centring
#:     changes the split ranking when h varies across samples (classification).
GRAD_NORMALIZATION: str = "weighted"


def normalize_gh_numpy(g: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-node gradient / hessian normalisation (see GRAD_NORMALIZATION)."""
    h_mean = float(h.mean()) + 1e-8
    h_n = h / h_mean
    if GRAD_NORMALIZATION == "centered":
        g_c = g - g.mean()
        g_n = g_c / (float(np.std(g_c)) + 1e-8)
    else:
        mu = float(g.sum()) / (float(h_n.sum()) + 1e-12)
        s = float(np.sqrt(np.mean((g - mu * h_n) ** 2 / np.maximum(h_n, 1e-12)))) + 1e-8
        g_n = g / s
    return g_n.astype(np.float32), h_n.astype(np.float32)


_MISSING_BIN: int = -1  # mirrors binning.MISSING_BIN; kept local to avoid circular import


def build_histogram_numpy(
    X_binned: np.ndarray,   # [N, F] int — pre-binned features (MISSING_BIN=-1 for NaN)
    g: np.ndarray,          # [N] float32 — gradients
    h: np.ndarray,          # [N] float32 — hessians
    node_id: np.ndarray,    # [N] int32 — leaf membership
    num_nodes: int,
    num_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build per-(node, feature, bin) gradient / hessian histograms.

    Samples with X_binned[:, f] == MISSING_BIN (-1) are skipped.
    Call build_missing_stats() separately to obtain their aggregates.
    """
    N, F = X_binned.shape
    flat, valid = _flat_bin_index(X_binned, node_id, num_bins)
    size = num_nodes * F * num_bins
    hist_G = np.bincount(flat, weights=g[:, None].repeat(F, 1)[valid], minlength=size)
    hist_H = np.bincount(flat, weights=h[:, None].repeat(F, 1)[valid], minlength=size)
    shape = (num_nodes, F, num_bins)
    return hist_G.reshape(shape).astype(np.float32), hist_H.reshape(shape).astype(np.float32)


def _flat_bin_index(X_binned, node_id, num_bins):
    """Flattened (node, feat, bin) index for every non-missing entry.
    np.bincount on this is far faster than np.add.at."""
    N, F = X_binned.shape
    valid = X_binned >= 0                                        # [N, F]
    idx = (node_id.astype(np.int64)[:, None] * F + np.arange(F)) * num_bins + X_binned
    return idx[valid], valid


def build_missing_stats(
    X_binned: np.ndarray,   # [N, F] int — MISSING_BIN=-1 marks NaN entries
    g: np.ndarray,          # [N] float32
    h: np.ndarray,          # [N] float32
    node_id: np.ndarray,    # [N] int32
    num_nodes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum g and h for missing-value samples per (node, feature).

    Returns
    -------
    G_miss : [num_nodes, F] float32
    H_miss : [num_nodes, F] float32
    """
    N, F = X_binned.shape
    G_miss = np.zeros((num_nodes, F), dtype=np.float32)
    H_miss = np.zeros((num_nodes, F), dtype=np.float32)
    for f in range(F):
        miss = X_binned[:, f] < 0
        if miss.any():
            np.add.at(G_miss[:, f], node_id[miss], g[miss])
            np.add.at(H_miss[:, f], node_id[miss], h[miss])
    return G_miss, H_miss


def build_all_histograms_numpy(
    X_binned: np.ndarray,   # [N, F] int — MISSING_BIN=-1 for NaN
    g: np.ndarray,          # [N] float32
    h: np.ndarray,          # [N] float32
    node_id: np.ndarray,    # [N] int
    num_nodes: int,
    num_bins: int,
    with_counts: bool = True,
):
    """Gradient / hessian / count histograms plus missing stats in one pass
    (shared flat index; one np.bincount per quantity).

    Returns hist_G, hist_H, hist_C  [num_nodes, F, B] and G_miss, H_miss,
    C_miss [num_nodes, F], all float32 (hist_C / C_miss are None when
    with_counts=False).
    """
    N, F = X_binned.shape
    nf = node_id.astype(np.int64)[:, None] * F + np.arange(F)          # [N, F]
    valid = X_binned >= 0
    all_valid = bool(valid.all())
    gw = np.broadcast_to(g[:, None], (N, F))
    hw = np.broadcast_to(h[:, None], (N, F))
    if all_valid:   # fast path: no boolean masking
        flat = (nf * num_bins + X_binned).ravel()
        gv, hv = gw.ravel(), hw.ravel()
    else:
        flat = (nf * num_bins + X_binned)[valid]
        gv, hv = gw[valid], hw[valid]
    size, msize = num_nodes * F * num_bins, num_nodes * F
    shape, mshape = (num_nodes, F, num_bins), (num_nodes, F)
    hist_G = np.bincount(flat, weights=gv, minlength=size).reshape(shape)
    hist_H = np.bincount(flat, weights=hv, minlength=size).reshape(shape)
    hist_C = np.bincount(flat, minlength=size).reshape(shape) if with_counts else None
    if all_valid:
        G_miss = np.zeros(mshape); H_miss = np.zeros(mshape); C_miss = np.zeros(mshape) if with_counts else None
    else:
        miss = ~valid
        mflat = nf[miss]
        G_miss = np.bincount(mflat, weights=gw[miss], minlength=msize).reshape(mshape)
        H_miss = np.bincount(mflat, weights=hw[miss], minlength=msize).reshape(mshape)
        C_miss = np.bincount(mflat, minlength=msize).reshape(mshape) if with_counts else None
    f32 = lambda a: None if a is None else a.astype(np.float32)
    return (f32(hist_G), f32(hist_H), f32(hist_C), f32(G_miss), f32(H_miss), f32(C_miss))


def build_count_histogram_numpy(
    X_binned: np.ndarray,   # [N, F] int — MISSING_BIN=-1 for NaN
    node_id: np.ndarray,    # [N] int32
    num_nodes: int,
    num_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-(node, feature, bin) sample counts, plus per-(node, feature)
    missing counts. Used to enforce min_samples_leaf at candidate level."""
    N, F = X_binned.shape
    flat, valid = _flat_bin_index(X_binned, node_id, num_bins)
    hist_C = np.bincount(flat, minlength=num_nodes * F * num_bins)
    miss_idx = (node_id.astype(np.int64)[:, None] * F + np.arange(F))[~valid]
    C_miss = np.bincount(miss_idx, minlength=num_nodes * F)
    return (hist_C.reshape(num_nodes, F, num_bins).astype(np.float32),
            C_miss.reshape(num_nodes, F).astype(np.float32))


def _bounded_gain(raw_gain: np.ndarray, tau: float) -> np.ndarray:
    raw_gain = np.maximum(raw_gain, 0.0)
    return 1.0 - np.exp(-raw_gain / tau)


def _trim_square(s: np.ndarray, r: float) -> np.ndarray:
    # Reference formula only; screening_split_numpy uses the cancellation-free
    # form 1 - r * exp(-norm_gain / tau).
    return np.square(np.maximum(1.0 - r * (1.0 - s), 0.0))


def screening_split_numpy(
    hist_G: np.ndarray,                     # [num_nodes, F, num_bins]
    hist_H: np.ndarray,
    params: ScreeningParams,
    G_miss: Optional[np.ndarray] = None,    # [num_nodes, F] — optional missing stats
    H_miss: Optional[np.ndarray] = None,
    hist_C: Optional[np.ndarray] = None,    # [num_nodes, F, num_bins] sample counts
    C_miss: Optional[np.ndarray] = None,    # [num_nodes, F] missing counts
    min_child: int = 0,
) -> dict:
    """Reference implementation: cumsum scan + Trim-and-Square per (node, feat),
    then per-node reduction across (feat, bin).

    When G_miss / H_miss are provided, each candidate split evaluates BOTH
    possible directions for missing values (left or right) and uses the
    direction that gives the higher gain (XGBoost-style default direction).

    When hist_C is provided and min_child > 0, candidates (and missing
    directions) that would leave fewer than min_child samples in either child
    are excluded before selection, as in LightGBM's min_data_in_leaf.

    Returns
    -------
    dict with:
        rho            [num_nodes, F, num_bins]   screened relevance
        best_feat      [num_nodes]
        best_bin       [num_nodes]
        best_rho       [num_nodes]
        accepted_mask  [num_nodes]
        default_dir    [num_nodes, F, num_bins]   0=miss→left, 1=miss→right
                                                  (only meaningful when G_miss given)
        grad_sw        [num_nodes, F, num_bins]   ∂rho/∂s_w (closed-form)
        grad_sr        [num_nodes, F, num_bins]   ∂rho/∂s_r
    """
    from typing import Optional as _Opt  # noqa: F401 (already imported at top)

    num_nodes, F, B = hist_G.shape
    tau = params.tau()
    lam = params.lam

    G_total = hist_G.sum(axis=2, keepdims=True)   # [N, F, 1]
    H_total = hist_H.sum(axis=2, keepdims=True)

    G_L = np.cumsum(hist_G, axis=2)
    H_L = np.cumsum(hist_H, axis=2)
    G_R = G_total - G_L
    H_R = H_total - H_L

    if G_miss is not None and H_miss is not None:
        # Expand to [num_nodes, F, 1] for broadcasting
        Gm = G_miss[:, :, np.newaxis]
        Hm = H_miss[:, :, np.newaxis]
        parent = (G_total ** 2) / (H_total + lam)  # G_total unchanged by missing routing

        # Option A: missing → left
        gain_A = (
            (G_L + Gm) ** 2 / (H_L + Hm + lam)
            + G_R ** 2 / (H_R + lam)
            - parent
        )
        # Option B: missing → right
        gain_B = (
            G_L ** 2 / (H_L + lam)
            + (G_R + Gm) ** 2 / (H_R + Hm + lam)
            - parent
        )
        raw_gain = np.maximum(gain_A, gain_B)
        default_dir = (gain_B > gain_A).astype(np.int8)  # 0=left, 1=right
    else:
        parent = (G_total ** 2) / (H_total + lam)
        raw_gain = (G_L ** 2) / (H_L + lam) + (G_R ** 2) / (H_R + lam) - parent
        default_dir = np.zeros((num_nodes, F, B), dtype=np.int8)

    if hist_C is not None and min_child > 0:
        C_total = hist_C.sum(axis=2, keepdims=True)
        C_L = np.cumsum(hist_C, axis=2)
        C_R = C_total - C_L
        if G_miss is not None and H_miss is not None:
            Cm = (C_miss if C_miss is not None else np.zeros(G_miss.shape, np.float32))[:, :, np.newaxis]
            ok_A = (C_L + Cm >= min_child) & (C_R >= min_child)
            ok_B = (C_L >= min_child) & (C_R + Cm >= min_child)
            gain_A = np.where(ok_A, gain_A, -np.inf)
            gain_B = np.where(ok_B, gain_B, -np.inf)
            raw_gain = np.maximum(gain_A, gain_B)
            default_dir = (gain_B > gain_A).astype(np.int8)
        else:
            raw_gain = np.where((C_L >= min_child) & (C_R >= min_child), raw_gain, -np.inf)

    raw_gain[..., -1] = -np.inf   # last bin: no right child
    default_dir[..., -1] = 0

    if params.gain_mode == "chi2":
        norm_gain = raw_gain
    else:
        norm_gain = raw_gain / np.maximum(H_total, 1.0)

    # Numerically stable form: q = r * (1 - s) = exp(ln r - norm_gain / tau).
    # Forming s first and then 1 - s cancels catastrophically in float32 once
    # norm_gain/tau > ~17, and r = exp(s_r) + 1 overflows for large thresholds
    # (e.g. gain_mode="chi2"); the log-space form avoids both.
    log_r = params.log_r()
    ng_clipped = np.maximum(norm_gain, 0.0)
    q = np.exp(np.minimum(log_r - ng_clipped / tau, 50.0))
    rho = np.square(np.maximum(1.0 - q, 0.0))
    rho[..., -1] = 0.0
    default_dir[..., -1] = 0

    # ------------------------------------------------------------------ #
    # Closed-form gradients ∂rho/∂s_w and ∂rho/∂s_r (Phase 3 groundwork)  #
    # With q = r*exp(-ng/tau), rho = (1 - q)^2:                          #
    # ∂rho/∂s_w = -2*sqrt(rho) * q * ng/tau^2 * (tau - eps)               #
    # ∂rho/∂s_r = -2*sqrt(rho) * q * (r-1)/r                              #
    # Both are 0 where rho == 0 (non-differentiable, subgradient=0).       #
    # ------------------------------------------------------------------ #
    eps = params.eps
    sqrt_rho = np.sqrt(np.maximum(rho, 0.0))
    frac_r = -np.expm1(-log_r)          # (r - 1) / r, overflow-free

    grad_sw = np.where(
        rho > 0.0,
        -2.0 * sqrt_rho * q * ng_clipped / (tau * tau) * (tau - eps),
        0.0,
    ).astype(np.float32)

    grad_sr = np.where(
        rho > 0.0,
        -2.0 * sqrt_rho * q * frac_r,
        0.0,
    ).astype(np.float32)

    # Select by normalised gain, not by rho. rho is a non-decreasing function
    # of norm_gain, so the max-gain candidate is accepted iff any candidate is
    # (identical result in exact arithmetic) — but rho saturates to 1.0 in
    # float32 when tau is small, and argmax over tied rho would then return
    # the first saturated candidate instead of the best one.
    key = np.where(np.isfinite(norm_gain), norm_gain, -np.inf)
    key[..., -1] = -np.inf
    best_flat = key.reshape(num_nodes, F * B).argmax(axis=1)
    best_feat = (best_flat // B).astype(np.int32)
    best_bin = (best_flat % B).astype(np.int32)
    best_rho = rho.reshape(num_nodes, F * B)[np.arange(num_nodes), best_flat].astype(np.float32)
    best_gain = np.maximum(
        key.reshape(num_nodes, F * B)[np.arange(num_nodes), best_flat], 0.0).astype(np.float32)
    accepted = best_rho > 0.0

    # Per-node scalar: default direction at the winning (feat, bin).
    # Exposed as "best_default_dir" so callers don't need to index into the
    # full [num_nodes, F, B] default_dir array — this key is also returned by
    # the Triton path, enabling a single code path in ScreeningTree / ObliviousTree.
    best_default_dir = np.array(
        [int(default_dir[n, best_feat[n], best_bin[n]]) for n in range(num_nodes)],
        dtype=np.int8,
    )

    return {
        "rho": rho,
        "best_feat": best_feat,
        "best_bin": best_bin,
        "best_rho": best_rho,
        "best_gain": best_gain,    # screened statistic x of the winning split
        "accepted_mask": accepted,
        "default_dir": default_dir,
        "best_default_dir": best_default_dir,
        "grad_sw": grad_sw,
        "grad_sr": grad_sr,
    }


def best_split_numpy(
    hist_G: np.ndarray,          # [K, F, B] float32 (normalised)
    hist_H: np.ndarray,
    params: ScreeningParams,
    G_miss: np.ndarray,          # [K, F] float32
    H_miss: np.ndarray,
    hist_C: np.ndarray,          # [K, F, B] float32 counts
    C_miss: np.ndarray,          # [K, F]
    min_child: int,
) -> dict:
    """screening_split_numpy restricted to what tree growth needs — the best
    candidate per node and the positive rho values — with the same float32
    arithmetic, so bit-identical selections, but far fewer [K, F, B]
    temporaries: no gradient / default-direction outputs, a single gain when
    the nodes have no missing values (both directions are then the same
    numbers), and rho evaluated only near the acceptance threshold.

    Returns best_feat, best_bin, best_gain, best_rho, accepted_mask,
    best_default_dir (per node) and rho_pos: per node, the rho values > 0
    in (feature, bin) order.
    """
    K, F, B = hist_G.shape
    tau, lam = params.tau(), params.lam
    f32 = np.float32
    G_total = hist_G.sum(axis=2, keepdims=True)
    H_total = hist_H.sum(axis=2, keepdims=True)
    G_L = np.cumsum(hist_G, axis=2); H_L = np.cumsum(hist_H, axis=2)
    G_R = G_total - G_L; H_R = H_total - H_L
    parent = (G_total ** 2) / (H_total + lam)
    has_miss = bool(np.any(C_miss > 0.5)) or bool(np.any(G_miss != 0)) or bool(np.any(H_miss != 0))
    if has_miss:
        Gm = G_miss[:, :, None]; Hm = H_miss[:, :, None]
        gain_A = (G_L + Gm) ** 2 / (H_L + Hm + lam) + G_R ** 2 / (H_R + lam) - parent
        gain_B = G_L ** 2 / (H_L + lam) + (G_R + Gm) ** 2 / (H_R + Hm + lam) - parent
    else:   # G_L + 0 == G_L exactly: gain_A and gain_B would be identical
        gain_A = G_L ** 2 / (H_L + lam) + G_R ** 2 / (H_R + lam) - parent
        gain_B = gain_A
    if min_child > 0:
        C_total = hist_C.sum(axis=2, keepdims=True)
        C_L = np.cumsum(hist_C, axis=2)
        C_R = C_total - C_L
        if has_miss:
            Cm = C_miss[:, :, None]
            gain_A[~((C_L + Cm >= min_child) & (C_R >= min_child))] = -np.inf
            gain_B[~((C_L >= min_child) & (C_R + Cm >= min_child))] = -np.inf
        else:
            gain_A[~((C_L >= min_child) & (C_R >= min_child))] = -np.inf
    raw_gain = np.maximum(gain_A, gain_B) if has_miss else gain_A
    raw_gain[..., -1] = -np.inf
    key = raw_gain if params.gain_mode == "chi2" else raw_gain / np.maximum(H_total, 1.0)
    key[np.isnan(key) | (key == np.inf)] = -np.inf   # never chosen (as reference)
    flat = key.reshape(K, F * B)
    best_flat = flat.argmax(axis=1)
    ar = np.arange(K)
    best_feat = (best_flat // B).astype(np.int32)
    best_bin = (best_flat % B).astype(np.int32)
    kbest = flat[ar, best_flat]

    # rho = (1 - r e^{-ng/tau})^2 is > 0 only where ng > tau ln r = t; evaluate
    # it (same expression as the reference) on a superset of those candidates.
    log_r = params.log_r()
    t = tau * log_r
    rho_pos, best_rho = [], np.zeros(K, f32)
    for k in range(K):
        fk = flat[k]
        idx = np.flatnonzero(fk > 0.5 * t) if t > 0 else np.flatnonzero(fk > 0)
        ng = fk[idx]
        q = np.exp(np.minimum(log_r - ng / tau, 50.0))
        rho = np.square(np.maximum(1.0 - q, 0.0))
        pos = rho > 0.0
        rho_pos.append(rho[pos])
        j = np.searchsorted(idx, best_flat[k])
        if j < len(idx) and idx[j] == best_flat[k]:
            best_rho[k] = rho[j]
    if has_miss:
        bA = gain_A.reshape(K, F * B)[ar, best_flat]
        bB = gain_B.reshape(K, F * B)[ar, best_flat]
        dd = ((bB > bA) & (best_bin < B - 1)).astype(np.int8)
    else:
        dd = np.zeros(K, np.int8)
    return {
        "best_feat": best_feat, "best_bin": best_bin,
        "best_gain": np.maximum(kbest, 0.0).astype(f32),
        "best_rho": best_rho, "accepted_mask": best_rho > 0.0,
        "best_default_dir": dd,
        "rho_pos": rho_pos,
    }
