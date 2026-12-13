"""
ScreeningTree — single regression decision tree using screening-based split
selection.

Design (CLAUDE.md § M1):
- Non-oblivious: each node independently chooses its best (feature, bin).
- Split criterion: screening transform applied to MSE gain.
- Stopping: max_depth, min_samples_leaf, or screening rejects all splits.

Two fitting modes:
  fit(X, y)             — standalone tree; gradients re-centred per node
                          (g_i = y_i − mean(y_node)); leaf value = mean(y_node).
  fit_gradients(X, g, h)— boosting mode; g/h are global residuals supplied by
                          the caller; leaf value = −G/(H+λ) (Newton step).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .binning import Binner
from .diagnostics import NodeDiagnostics, PackedDiagnostics, ScreeningDiagnostics
from .screening_split import (
    ScreeningParams,
    best_split_numpy,
    build_all_histograms_numpy,
)

from . import _numba_kernels as _nb

#: Use the compiled (numba) CPU kernels when numba is installed. The NumPy
#: path stays available (set False, or IBU_BOOST_NO_NUMBA=1) as the reference.
USE_NUMBA: bool = True
#: growth="leafwise" with numba: grow each tree in one compiled call (False:
#: the Python loop with the numba kernels; same result, kept as reference).
USE_COMPILED_GROWER: bool = True
#: Compiled path: also record rho_mean / rho_median per node (costs an exp per
#: accepted candidate plus a median; ~half of split-search time). Otherwise
#: they are NaN; n_accepted, accept_rate and rho_max are always exact.
FULL_DIAGNOSTICS: bool = False
#: Use threads only when features x bins >= this.
PAR_MIN_CELLS: int = 1024


def _resolve_threads(n_jobs, cells: int) -> int:
    """n_jobs -> thread count. None (default) = automatic from the histogram
    size (features x bins): 1 below PAR_MIN_CELLS, 4 below 32768, else 8 —
    a split's work is small, so more threads mostly add synchronisation
    (measured on 16-35 benchmark datasets, 24-thread hybrid CPU).
    -1 = all cores; k = min(k, all cores)."""
    import numba
    top = numba.config.NUMBA_NUM_THREADS
    if n_jobs is None:
        want = 1 if cells < PAR_MIN_CELLS else (4 if cells < 32768 else 8)
        return max(1, min(want, top))
    if n_jobs < 0:
        return top
    return max(1, min(int(n_jobs), top))


def _numba_set_threads(n: int) -> None:
    import numba
    if numba.get_num_threads() != n:
        numba.set_num_threads(n)
_POOL = None    # histogram scratch reused across trees by the compiled grower

_TRITON_AVAILABLE: bool | None = None   # cached after first check


def _triton_available() -> bool:
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is None:
        try:
            import torch
            _TRITON_AVAILABLE = torch.cuda.is_available()
        except ImportError:
            _TRITON_AVAILABLE = False
    return _TRITON_AVAILABLE


def _median(v: np.ndarray) -> float:
    """np.median of a non-empty 1-D array, without its per-call overhead."""
    n = len(v)
    if n == 1:
        return float(v[0])
    k = n // 2
    p = np.partition(v, [k - 1, k] if n % 2 == 0 else k)
    return float(p[k]) if n % 2 else float(np.mean(p[k - 1:k + 1]))


# ---------------------------------------------------------------------------
# Internal node representation
# ---------------------------------------------------------------------------


@dataclass
class _Node:
    node_id: int
    depth: int
    n_samples: int = 0

    is_leaf: bool = False
    leaf_value: float = 0.0

    split_feature: int = -1
    split_bin: int = -1
    split_threshold: float = float("nan")
    default_dir: int = 0  # 0=missing→left, 1=missing→right
    split_gain: float = float("nan")  # screened statistic x of the chosen split
    left_child: int = -1
    right_child: int = -1


# ---------------------------------------------------------------------------
# ScreeningTree
# ---------------------------------------------------------------------------


class ScreeningTree:
    """Single regression tree with screening-based split selection.

    Parameters
    ----------
    max_depth : int
        Maximum tree depth (root is depth 0).
    min_samples_leaf : int
        Minimum samples in each child after a split.
    num_bins : int
        Maximum quantile bins per feature (passed to Binner).
    params : ScreeningParams or None
        Screening scalars. None → ScreeningParams() defaults.
    growth : {"depthwise", "leafwise"}
        depthwise: split every node whose best split passes screening, level
        by level, up to max_depth. leafwise: best-first — repeatedly split
        the leaf with the largest loss reduction among accepted splits, up to
        ``max_leaves`` leaves (and max_depth); screening is the stopping rule.
    max_leaves : int
        Leaf budget for growth="leafwise".
    shrinkage : float
        k ≥ 0. Soft screening: every split's effect is shrunk by
        w = max(0, 1 − k / x), x = its screened statistic (≈ χ²₁ under the
        null), i.e. child value = parent value + w · (child − parent),
        applied top-down (positive-part James–Stein). 0 = off.
    n_jobs : int or None
        Threads for CPU leaf-wise growth with numba (features are split
        across threads; the tree is the same for any value). None = chosen
        from the histogram size (1, 4 or 8); -1 = all cores; k = k threads.
    """

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 20,
        num_bins: int = 255,
        params: Optional[ScreeningParams] = None,
        device: str = "cpu",
        growth: str = "depthwise",
        max_leaves: int = 31,
        shrinkage: float = 0.0,
        n_jobs: Optional[int] = None,
    ):
        if growth not in ("depthwise", "leafwise"):
            raise ValueError(f"growth must be 'depthwise' or 'leafwise', got {growth!r}")
        self.growth = growth
        self.n_jobs = n_jobs
        self.max_leaves = max_leaves
        self.shrinkage = shrinkage
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.num_bins = num_bins
        self.params = params if params is not None else ScreeningParams()
        self._device = device

        self._binner: Optional[Binner] = None
        self._packed = None              # compiled growth: node arrays
        self._nodes: list[_Node] = []
        self._diagnostics: Optional[ScreeningDiagnostics] = None
        self._X_gpu = None   # pre-loaded CUDA tensor (int32 binned X)
        self._g_gpu = None   # pre-loaded CUDA tensor (float32 raw gradients)
        self._h_gpu = None   # pre-loaded CUDA tensor (float32 raw hessians)
        self._y_gpu = None   # pre-loaded CUDA tensor (float32 targets, standalone)
        self._mode: str = "standalone"   # "standalone" | "boosting"
        self._feature_map = None         # column subsampling: local -> original

    # ------------------------------------------------------------------ #
    # Public fit interfaces                                                #
    # ------------------------------------------------------------------ #

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        binner: Optional[Binner] = None,
        X_binned: Optional[np.ndarray] = None,
        X_gpu=None,
    ) -> "ScreeningTree":
        """Standalone tree: gradients recentred per node (g_i = y_i − μ_node)."""
        y = np.asarray(y, dtype=np.float32)
        self._mode = "standalone"

        if X_binned is not None:
            self._binner = binner
        else:
            X = np.asarray(X, dtype=np.float64)
            self._binner = Binner(self.num_bins)
            X_binned = self._binner.fit_transform(X).astype(np.int32)

        self._y_offset = float(np.mean(y)) if len(y) else 0.0
        g = (y - self._y_offset).astype(np.float32)   # globally centred: keeps the
        h = np.ones_like(g)                           # per-node shift well-conditioned
        if self._device == "cuda":
            import torch
            g = torch.from_numpy(g).cuda(); h = torch.from_numpy(h).cuda()

        self._maybe_upload_X(X_binned, X_gpu=X_gpu)
        self._grow(X_binned, g, h)
        return self

    def fit_gradients(
        self,
        X: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        binner: Optional[Binner] = None,
        *,
        X_binned: Optional[np.ndarray] = None,
        X_gpu=None,
        g_gpu=None,
        h_gpu=None,
        feature_map=None,
    ) -> "ScreeningTree":
        """Boosting mode: g/h supplied externally; leaf = −G/(H+λ).

        Parameters
        ----------
        X       : (N, F) float — original features.
        g       : (N,)   float32 — first-order gradient from the loss.
        h       : (N,)   float32 — second-order gradient (hessian).
        binner  : pre-fitted Binner to reuse (avoids re-fitting quantiles per round).
        X_binned: optional pre-computed binned X (skips binner.transform).
        X_gpu   : optional pre-loaded GPU tensor for X_binned (skips re-upload).
        g_gpu   : optional pre-loaded GPU tensor for g (skips per-round upload).
        h_gpu   : optional pre-loaded GPU tensor for h.
        feature_map: optional int array; column j of X_binned / X_gpu is
                  original feature feature_map[j] (column subsampling).
                  Splits are stored with original feature indices.
        """
        if g_gpu is None:
            g = np.asarray(g, dtype=np.float32)
            h = np.asarray(h, dtype=np.float32)
        self._mode = "boosting"

        if X_binned is not None:
            self._binner = binner
        elif binner is not None:
            X = np.asarray(X, dtype=np.float64)
            self._binner = binner
            X_binned = binner.transform(X).astype(np.int32)
        else:
            X = np.asarray(X, dtype=np.float64)
            self._binner = Binner(self.num_bins)
            X_binned = self._binner.fit_transform(X).astype(np.int32)

        self._feature_map = None if feature_map is None else np.asarray(feature_map, np.int64)
        if self._device == "cuda":
            import torch
            g = g_gpu if g_gpu is not None else torch.from_numpy(g).cuda()
            h = h_gpu if h_gpu is not None else torch.from_numpy(h).cuda()

        self._maybe_upload_X(X_binned, X_gpu=X_gpu)
        self._grow(X_binned, g, h)
        return self

    def _maybe_upload_X(self, X_binned: np.ndarray, X_gpu=None) -> None:
        """Upload X_binned to GPU once at fit start (device='cuda' only).

        If X_gpu is provided (pre-loaded by caller), reuse it to avoid
        redundant round-to-round uploads.
        """
        if self._device == "cuda":
            if X_gpu is not None:
                self._X_gpu = X_gpu
            else:
                import torch
                self._X_gpu = torch.from_numpy(X_binned).cuda()
        else:
            self._X_gpu = None

    # ------------------------------------------------------------------ #
    # Level-wise growth with histogram subtraction                         #
    # ------------------------------------------------------------------ #

    def _grow(self, X_binned: np.ndarray, g, h) -> None:
        """Grow the tree level by level.

        Every training row carries the id of the node it currently sits in
        (``leaf_of``). Per level:
          * per-node sums (one bincount each) give the leaf values and the
            normalisation constants;
          * raw G / H / count histograms are built only for the smaller child
            of each split, the larger one is parent − smaller;
          * missing-value stats are node total − Σ bins;
          * the per-node gradient normalisation (GRAD_NORMALIZATION) is affine
            per node, so it is applied to the histograms, not to the rows.
        g / h: raw per-row arrays (NumPy, or CUDA tensors in cuda mode); in
        standalone mode g = y − mean(y) and h = 1. In cuda mode rows never
        leave the GPU and there is one host transfer per level.
        """
        from . import screening_split as _ss

        cuda = self._device == "cuda"
        boosting = self._mode == "boosting"
        weighted = _ss.GRAD_NORMALIZATION == "weighted"
        lam = self.params.lam
        msl = self.min_samples_leaf
        B = self._binner.max_bins()
        N, F = X_binned.shape

        use_nb = False
        if cuda:
            import torch
            from .kernels.screening_split_triton import (
                build_hist3_rows_triton,
                node_sums_triton,
                screening_split_triton,
            )
            X = self._X_gpu
            dev = X.device
            g = g.float().contiguous(); h = h.float().contiguous()
            W = torch.stack([torch.ones_like(g), g, h,
                             g * g / h.clamp_min(1e-12), g * g])     # [5, N]
            leaf_of = torch.zeros(N, dtype=torch.int64, device=dev)

            def node_sums(lo, K):
                return node_sums_triton(leaf_of, W, lo, K).cpu().numpy()

            def build_hist(slot_of_node, K):
                slot = torch.from_numpy(slot_of_node).to(dev)[leaf_of]
                rows = torch.nonzero(slot >= 0).squeeze(1)
                return build_hist3_rows_triton(X, g, h, rows.int(), slot[rows].int(), K, B)

            def to_dev(*arrays):    # one host -> device copy for all
                t = torch.from_numpy(np.stack(arrays).astype(np.float32)).to(dev)
                return tuple(t)
        else:
            X = X_binned
            g = np.asarray(g, np.float32); h = np.asarray(h, np.float32)
            g64, h64 = g.astype(np.float64), h.astype(np.float64)
            weights = (g64, h64, g64 * g64 / np.maximum(h64, 1e-12), g64 * g64)
            use_nb = _nb.AVAILABLE and USE_NUMBA
            if use_nb:
                X = np.ascontiguousarray(X, dtype=np.int32)
                if self.growth == "leafwise" and USE_COMPILED_GROWER:
                    return self._grow_leafwise_compiled(X, g, h, boosting, weighted, B)
            leaf_of = np.zeros(N, dtype=np.int64)
            # Row partition: the (sorted) training rows of every unsplit node.
            # Per-node work then touches only that node's rows. Sums are
            # sequential bincounts in row order, as a global bincount would
            # do, so the numbers are bit-identical to the unpartitioned path.
            rows_of = {0: np.arange(N)}

            def gather(ids):
                parts = [rows_of[i] for i in ids]
                lab = np.repeat(np.arange(len(ids)), [len(r) for r in parts])
                return (parts[0] if len(parts) == 1 else np.concatenate(parts)), lab

            def node_sums(lo, K):
                sel, lab = gather(range(lo, lo + K))
                cols = [np.bincount(lab, minlength=K).astype(np.float64)]
                cols += [np.bincount(lab, weights=w[sel], minlength=K) for w in weights]
                return np.stack(cols)

            def build_hist(slot_of_node, K):
                ids = np.flatnonzero(slot_of_node >= 0)
                ids = ids[np.argsort(slot_of_node[ids], kind="stable")]
                sel, lab = gather(ids)
                if use_nb:
                    return _nb.hist_rows(X, g, h, sel, lab, K, B)
                hG, hH, hC, *_ = build_all_histograms_numpy(
                    X[sel], g[sel], h[sel], lab, K, B)
                return np.stack([hG, hH, hC]).astype(np.float64)

            def to_dev(*arrays):
                return tuple(np.asarray(a, dtype=np.float64) for a in arrays)

        root = _Node(node_id=0, depth=0, n_samples=N)
        self._nodes = [root]
        parent = [-1]
        self._arrays = None
        self._diagnostics = ScreeningDiagnostics()
        n_cand = int((B - 1) * F)
        any_missing = bool((X < 0).any())    # MISSING_BIN = -1

        def leaf_diag(nd):
            self._diagnostics.nodes.append(NodeDiagnostics(
                node_id=nd.node_id, depth=nd.depth, n_samples=nd.n_samples,
                n_candidates=0, n_accepted=0, accept_rate=0.0,
                rho_max=0.0, rho_mean=float("nan"), rho_median=float("nan"),
                split_found=False,
            ))

        def splittable(nd):
            return nd.depth < self.max_depth and nd.n_samples >= 2 * msl

        def set_leaf_values(nodes):
            """Sums for nodes with contiguous ids -> n_samples, leaf_value; [5, K]."""
            S = node_sums(nodes[0].node_id, len(nodes))   # rows: n, G, H, Σg²/h, Σg²
            for k, nd in enumerate(nodes):
                n, G, H = S[0, k], S[1, k], S[2, k]
                nd.n_samples = int(round(n))
                nd.leaf_value = (float(-G / (H + lam)) if boosting
                                 else float(self._y_offset + G / max(n, 1.0)))
            return S

        def stack(parts):
            return torch.stack(parts, 1) if cuda else np.stack(parts, 1)

        def evaluate(cand, Scols, raw):
            """Best screened split of each node in ``cand`` (raw: [3, K, F, B],
            Scols: [5, K] sums in cand order). Appends diagnostics."""
            K = len(cand)
            nk, Gk, Hk, Qk, GGk = Scols
            # per-node affine normalisation: g' = a (g − c), h' = b h
            if boosting:
                hm = Hk / nk + 1e-8
                b = 1.0 / hm
                if weighted:
                    hsum = Hk / hm
                    mu = Gk / (hsum + 1e-12)
                    r2 = hm * Qk - 2.0 * mu * Gk + mu * mu * hsum
                    a = 1.0 / (np.sqrt(np.maximum(r2, 0.0) / nk) + 1e-8)
                    c = np.zeros(K)
                else:
                    c = Gk / nk
                    a = 1.0 / (np.sqrt(np.maximum(GGk / nk - c * c, 0.0)) + 1e-8)
            else:
                a, c, b = np.ones(K), Gk / nk, np.ones(K)

            if use_nb:
                P = self.params
                o = _nb.evaluate_nodes(
                    raw[0], raw[1], raw[2], np.ascontiguousarray(nk), np.ascontiguousarray(Gk),
                    np.ascontiguousarray(Hk), np.asarray(a, np.float64), np.asarray(c, np.float64),
                    np.asarray(b, np.float64), float(P.lam), P.tau(), P.log_r(),
                    P.gain_mode == "chi2", float(msl), any_missing, FULL_DIAGNOSTICS)
                feat_h, bin_h, gain_h, dd_h, nl_h, acc_h = o[0], o[1], o[2], o[3], o[4], o[5] > 0
                diag = [(int(o[7, i]), float(o[8, i]), float(o[9, i]), float(o[10, i]))
                        for i in range(K)]
                return finish(cand, feat_h, bin_h, gain_h, dd_h, nl_h, acc_h, diag, a, b)

            rG, rH, rC = raw[0], raw[1], raw[2]
            nk_, Gk_, Hk_, a_, c_, b_ = to_dev(nk, Gk, Hk, a, c, b)
            if any_missing:
                Cm = nk_[:, None] - rC.sum(-1)
                no_miss = Cm < 0.5
                Gm = Gk_[:, None] - rG.sum(-1)
                Hm = Hk_[:, None] - rH.sum(-1)
                Gm[no_miss] = 0.0; Hm[no_miss] = 0.0; Cm[no_miss] = 0.0
            else:   # what the masking above yields when no row is missing
                Cm = Gm = Hm = (torch.zeros((K, F), dtype=rG.dtype, device=dev) if cuda
                                else np.zeros((K, F)))
            if not cuda and not c.any():   # rG - 0 * rC == rG exactly
                hG = a_[:, None, None] * rG
            else:
                hG = a_[:, None, None] * (rG - c_[:, None, None] * rC)
            hH = b_[:, None, None] * rH
            Gm = a_[:, None] * (Gm - c_[:, None] * Cm)
            Hm = b_[:, None] * Hm

            if cuda:
                out = screening_split_triton(
                    hG.contiguous(), hH.contiguous(), self.params,
                    Gm.contiguous(), Hm.contiguous(),
                    hist_C=rC.contiguous(), C_miss=Cm.contiguous(), min_child=msl)
                bf = out["best_feat"].long().clamp_min(0)
                bb = out["best_bin"].long().clamp_min(0)
                dd = out["best_default_dir"].long()
                ar = torch.arange(K, device=dev)
                n_left = (rC[ar, bf].cumsum(1).gather(1, bb[:, None]).squeeze(1)
                          + Cm[ar, bf] * (dd == 0))
                host = torch.stack([out["best_feat"].double(), out["best_bin"].double(),
                                    out["best_gain"].double(), out["accepted_mask"].double(),
                                    dd.double(), n_left.double(),
                                    out["best_rho"].double()]).cpu().numpy()
                feat_h, bin_h, gain_h, acc_h, dd_h, nl_h, rho_h = host
                rho_pos = None
            else:
                out = best_split_numpy(
                    hG.astype(np.float32), hH.astype(np.float32), self.params,
                    Gm.astype(np.float32), Hm.astype(np.float32),
                    rC.astype(np.float32), Cm.astype(np.float32), msl)
                feat_h = out["best_feat"]; bin_h = out["best_bin"]; gain_h = out["best_gain"]
                acc_h = out["accepted_mask"]; dd_h = out["best_default_dir"]
                rho_h = out["best_rho"]; rho_pos = out["rho_pos"]
                ar = np.arange(K)
                bf = np.maximum(feat_h, 0).astype(np.int64); bb = np.maximum(bin_h, 0).astype(np.int64)
                nl_h = (np.cumsum(rC[ar, bf], axis=1)[ar, bb]
                        + Cm[ar, bf] * (dd_h == 0))

            diag = []
            for i in range(K):
                if rho_pos is not None:
                    accepted_vals = rho_pos[i]
                    rho_max = float(accepted_vals.max()) if len(accepted_vals) else 0.0
                else:
                    rho_max = float(rho_h[i])
                    accepted_vals = np.array([rho_max])[:int(rho_max > 0.0)]
                n_acc = len(accepted_vals)
                diag.append((n_acc, rho_max,
                             float(accepted_vals.mean()) if n_acc > 0 else float("nan"),
                             _median(accepted_vals) if n_acc > 0 else float("nan")))
            return finish(cand, feat_h, bin_h, gain_h, dd_h, nl_h, acc_h, diag, a, b)

        def finish(cand, feat_h, bin_h, gain_h, dd_h, nl_h, acc_h, diag, a, b):
            results = []
            for i, nd in enumerate(cand):
                n_acc, rho_max, rho_mean, rho_median = diag[i]
                self._diagnostics.nodes.append(NodeDiagnostics(
                    node_id=nd.node_id, depth=nd.depth, n_samples=nd.n_samples,
                    n_candidates=n_cand, n_accepted=n_acc,
                    accept_rate=n_acc / n_cand if n_cand > 0 else 0.0,
                    rho_max=rho_max, rho_mean=rho_mean, rho_median=rho_median,
                    split_found=bool(acc_h[i]),
                ))
                n_l = int(round(float(nl_h[i]))); n_r = nd.n_samples - n_l
                results.append({
                    "ok": bool(acc_h[i]) and n_l >= msl and n_r >= msl,
                    "feat": int(feat_h[i]), "bin": int(bin_h[i]), "dd": int(dd_h[i]),
                    "gain": float(gain_h[i]), "n_l": n_l, "n_r": n_r,
                    # loss reduction on the raw gradient scale (x · s² / mean h),
                    # comparable across nodes — the leaf-wise priority
                    "prio": float(gain_h[i]) * float(b[i]) / float(a[i]) ** 2,
                })
            return results

        fmap = getattr(self, "_feature_map", None)
        local_feat = {}

        def apply_split(nd, r):
            local_feat[nd.node_id] = r["feat"]
            nd.split_feature = r["feat"] if fmap is None else int(fmap[r["feat"]])
            nd.split_bin = r["bin"]
            nd.split_threshold = self._binner.threshold(nd.split_feature, nd.split_bin)
            nd.default_dir = r["dd"]
            nd.split_gain = r["gain"]
            L = _Node(len(self._nodes), nd.depth + 1, n_samples=r["n_l"])
            R = _Node(len(self._nodes) + 1, nd.depth + 1, n_samples=r["n_r"])
            nd.left_child, nd.right_child = L.node_id, R.node_id
            self._nodes += [L, R]
            parent.extend([nd.node_id, nd.node_id])
            return L, R

        def route(split_nodes):
            nonlocal leaf_of
            M = len(self._nodes)
            feat_of = np.zeros(M, np.int64); bin_of = np.zeros(M, np.int64)
            dd_of = np.zeros(M, np.int64); left_of = np.full(M, -1, np.int64)
            for p in split_nodes:
                feat_of[p.node_id] = local_feat[p.node_id]; bin_of[p.node_id] = p.split_bin
                dd_of[p.node_id] = int(p.default_dir == 1); left_of[p.node_id] = p.left_child
            if cuda:
                tab = torch.from_numpy(np.stack([left_of, feat_of, bin_of, dd_of])).to(dev)
                lt, ft, bt, dt = tab[:, leaf_of]
                x = X.gather(1, ft[:, None]).squeeze(1)
                right = (x > bt) | ((x < 0) & (dt > 0))
                leaf_of = torch.where(lt >= 0, lt + right.long(), leaf_of)
            else:
                for p in split_nodes:
                    rows = rows_of.pop(p.node_id)
                    x = X[rows, local_feat[p.node_id]]
                    right = (x > p.split_bin) | ((x < 0) & (p.default_dir == 1))
                    leaf_of[rows] = p.left_child + right
                    rows_of[p.left_child] = rows[~right]
                    rows_of[p.right_child] = rows[right]

        def child_hists(jobs):
            """jobs: (parent raw [3, F, B], smaller child, larger child) ->
            {node_id: raw [3, F, B]} for both children (subtraction trick)."""
            slot_of = np.full(len(self._nodes), -1, np.int64)
            for j, (_, small, _) in enumerate(jobs):
                slot_of[small.node_id] = j
            small_raw = build_hist(slot_of, len(jobs))
            out = {}
            for j, (praw, small, large) in enumerate(jobs):
                s_ = small_raw[:, j]
                l_ = praw - s_
                empty = l_[2] < 0.5
                l_[0][empty] = 0.0; l_[1][empty] = 0.0; l_[2][empty] = 0.0
                out[small.node_id], out[large.node_id] = s_, l_
            return out

        def order(L, R):
            return (L, R) if L.n_samples <= R.n_samples else (R, L)

        raw_of = {0: build_hist(np.array([0], np.int64), 1)[:, 0]}
        if self.growth == "depthwise":
            level = [root]
            while level:
                S = set_leaf_values(level)            # a level's ids are contiguous
                cand, cols = [], []
                for k, nd in enumerate(level):
                    if splittable(nd):
                        cand.append(nd); cols.append(k)
                    else:
                        nd.is_leaf = True; leaf_diag(nd)
                if not cand:
                    break
                res = evaluate(cand, S[:, cols], stack([raw_of[nd.node_id] for nd in cand]))
                split, next_level = [], []
                for nd, r in zip(cand, res):
                    if not r["ok"]:
                        nd.is_leaf = True
                        continue
                    L, R = apply_split(nd, r)
                    split.append((nd, L, R)); next_level += [L, R]
                if not split:
                    break
                route([nd for nd, _, _ in split])
                jobs = [(raw_of[nd.node_id], *order(L, R)) for nd, L, R in split
                        if splittable(L) or splittable(R)]
                raw_of = child_hists(jobs) if jobs else {}
                level = next_level
        else:
            # Best-first: always split the leaf with the largest loss
            # reduction among those whose split passes screening; stop at
            # max_leaves or when no leaf has an accepted split.
            frontier = {}

            def consider(nodes, S):
                cand, cols = [], []
                for k, nd in enumerate(nodes):
                    if splittable(nd):
                        cand.append(nd); cols.append(k)
                    else:
                        nd.is_leaf = True; leaf_diag(nd)
                if not cand:
                    return
                res = evaluate(cand, S[:, cols], stack([raw_of[nd.node_id] for nd in cand]))
                for nd, r in zip(cand, res):
                    if r["ok"]:
                        frontier[nd.node_id] = (nd, r)
                    else:
                        nd.is_leaf = True

            consider([root], set_leaf_values([root]))
            n_leaves = 1
            while frontier and n_leaves < self.max_leaves:
                nd, r = frontier.pop(max(frontier, key=lambda k: frontier[k][1]["prio"]))
                L, R = apply_split(nd, r)
                n_leaves += 1
                route([nd])
                S = set_leaf_values([L, R])
                if splittable(L) or splittable(R):
                    raw_of.update(child_hists([(raw_of[nd.node_id], *order(L, R))]))
                raw_of.pop(nd.node_id, None)
                consider([L, R], S)
            unsplit = set(frontier)
            for nd, _ in frontier.values():
                nd.is_leaf = True
            for d in self._diagnostics.nodes:          # accepted but never expanded
                if d.node_id in unsplit:
                    d.split_found = False

        self._parent = np.asarray(parent, dtype=np.int64)
        self._train_leaf_of = leaf_of      # NumPy, or CUDA tensor in cuda mode
        if self.shrinkage > 0:
            self._apply_shrinkage(self.shrinkage)

    def _grow_leafwise_compiled(self, X, g, h, boosting, weighted, B) -> None:
        """growth="leafwise" on CPU, the whole tree in one numba call
        (bit-identical to the Python loop with the numba kernels)."""
        N, F = X.shape
        self._grow_compiled(X, g, h, np.arange(N), np.arange(F), None,
                            bool((X < 0).any()), boosting, weighted, B,
                            getattr(self, "_feature_map", None))

    def fit_compiled(self, X_binned, g, h, rows, cols, binner, ctx) -> "ScreeningTree":
        """Boosting fit on rows ``rows`` and columns ``cols`` of the full
        binned matrix (no subsample copies). ctx: per-fit cache shared by the
        booster's trees (B, any_missing, X transposed for threads)."""
        self._mode = "boosting"
        self._binner = binner
        self._feature_map = cols
        from . import screening_split as _ss
        self._grow_compiled(X_binned, g, h, rows, cols, ctx, ctx["any_missing"], True,
                            _ss.GRAD_NORMALIZATION == "weighted", ctx["B"], cols)
        return self

    def _grow_compiled(self, X, g, h, rows, cols, ctx, any_missing, boosting, weighted,
                       B, fmap) -> None:
        global _POOL
        F = len(cols)
        shape = (self.max_leaves + 1, F, B, 3)
        if _POOL is None or _POOL.shape != shape:
            _POOL = np.empty(shape)
        P = self.params
        mode = (0 if weighted else 1) if boosting else 2
        nt = _resolve_threads(self.n_jobs, F * B)
        par = nt > 1 and not FULL_DIAGNOSTICS
        if par:
            _numba_set_threads(nt)
            Xt = None if ctx is None else ctx.get("Xt")
            if Xt is None:
                Xt = np.ascontiguousarray(X.T)
                if ctx is not None:
                    ctx["Xt"] = Xt
        else:
            Xt = X[:1].T.copy()          # unused placeholder of the right type
        ni, nfl, leaf_of, diag = _nb.grow_leafwise(
            X, g, h, np.asarray(rows, np.int64), np.asarray(cols, np.int64),
            int(self.max_leaves), int(min(self.max_depth, 1 << 30)),
            float(self.min_samples_leaf), float(P.lam), P.tau(), P.log_r(),
            P.gain_mode == "chi2", any_missing, mode,
            float(getattr(self, "_y_offset", 0.0)), _POOL, FULL_DIAGNOSTICS,
            Xt, par)
        leaf = ni[:, 8] == 1
        feat = np.where(leaf, -1, ni[:, 2])
        if fmap is not None:
            feat = np.where(leaf, -1, fmap[np.maximum(feat, 0)])
        thr = np.full(len(ni), np.nan)
        if (~leaf).any():
            thr[~leaf] = self._binner.thresholds(feat[~leaf], ni[~leaf, 3])
        val = nfl[:, 0].copy()
        if self.shrinkage > 0:
            val = _nb.shrink_values(ni[:, 7], nfl[:, 1], val, float(self.shrinkage))
        # Nodes stay as arrays; _Node objects are only built if something
        # asks for self._nodes (see _nodes property).
        self._packed = dict(ni=ni, val=val, gain=nfl[:, 1], feat=feat, thr=thr)
        self._nodes_list = None
        self._arrays = None
        self._diagnostics = PackedDiagnostics(diag, ni[:, 0], ni[:, 1], int((B - 1) * F))
        self._parent = ni[:, 7].copy()
        self._train_leaf_of = leaf_of

    def full_train_predictions(self, X_binned) -> np.ndarray:
        """Predictions for every row of X_binned after fit_compiled: the
        rows the tree was grown on from the routing done during growth, the
        others by traversal. Equals predict_binned(X_binned)."""
        if self.__dict__.get("_packed") is None:       # pruned / materialised
            return self.predict_binned(X_binned)
        feat, _thr, left, right, ddir, leaf, val = self._node_arrays()
        lo = self._train_leaf_of
        out = np.empty(len(X_binned), np.float32)
        seen = lo >= 0
        out[seen] = val[lo[seen]]
        others = np.flatnonzero(~seen)
        if len(others):
            sbin = np.maximum(self._packed["ni"][:, 3], 0)
            _nb.predict_rows(X_binned, others, feat, sbin, left, right, ddir, leaf, val, out)
        return out

    # ------------------------------------------------------------------ #
    # Node storage: a list of _Node, or (compiled growth) packed arrays    #
    # ------------------------------------------------------------------ #

    @property
    def _nodes(self) -> list:
        if self.__dict__.get("_nodes_list") is None:
            pk = self.__dict__.get("_packed")
            self._nodes_list = [] if pk is None else self._unpack_nodes(pk)
            self._packed = None          # the list is the truth from now on
        return self._nodes_list

    @_nodes.setter
    def _nodes(self, value) -> None:
        self._nodes_list = value
        self._packed = None

    @staticmethod
    def _unpack_nodes(pk) -> list:
        ni = pk["ni"].tolist(); val = pk["val"].tolist(); gain = pk["gain"].tolist()
        feat = pk["feat"].tolist(); thr = pk["thr"].tolist()
        nodes = []
        for i, (depth, n, _f, sbin, dd, left, right, _p, is_leaf) in enumerate(ni):
            nd = _Node(node_id=i, depth=depth, n_samples=n,
                       is_leaf=bool(is_leaf), leaf_value=val[i])
            if not is_leaf:
                nd.split_feature = feat[i]; nd.split_bin = sbin
                nd.split_threshold = thr[i]; nd.default_dir = dd
                nd.split_gain = gain[i]
                nd.left_child, nd.right_child = left, right
            nodes.append(nd)
        return nodes

    def _apply_shrinkage(self, k: float) -> None:
        """Shrink each split's effect by max(0, 1 − k/x), top-down."""
        raw = [nd.leaf_value for nd in self._nodes]      # ids == list positions here
        for nd in self._nodes[1:]:                       # parents come first (BFS ids)
            p = self._nodes[self._parent[nd.node_id]]
            x = p.split_gain
            w = max(0.0, 1.0 - k / x) if x > 0 else 0.0
            nd.leaf_value = p.leaf_value + w * (raw[nd.node_id] - raw[p.node_id])
        self._arrays = None

    # ------------------------------------------------------------------ #
    # Predict                                                              #
    # ------------------------------------------------------------------ #

    def _node_arrays(self):
        """Flatten the node list into arrays indexed by node_id (cached)."""
        pk = self.__dict__.get("_packed")
        if getattr(self, "_arrays", None) is None and pk is not None:
            ni = pk["ni"]
            leaf = ni[:, 8] == 1
            self._arrays = (np.maximum(pk["feat"], 0), np.nan_to_num(pk["thr"], nan=0.0),
                            np.maximum(ni[:, 5], 0), np.maximum(ni[:, 6], 0),
                            ni[:, 4] == 1, leaf, pk["val"].astype(np.float32))
        if getattr(self, "_arrays", None) is None:
            n = max(nd.node_id for nd in self._nodes) + 1
            feat = np.zeros(n, np.int64); thr = np.zeros(n, np.float64)
            left = np.zeros(n, np.int64); right = np.zeros(n, np.int64)
            ddir = np.zeros(n, bool); leaf = np.ones(n, bool); val = np.zeros(n, np.float32)
            for nd in self._nodes:
                i = nd.node_id
                leaf[i] = nd.is_leaf; val[i] = nd.leaf_value
                if not nd.is_leaf:
                    feat[i] = nd.split_feature; thr[i] = nd.split_threshold
                    left[i] = nd.left_child; right[i] = nd.right_child
                    ddir[i] = nd.default_dir == 1
            self._arrays = (feat, thr, left, right, ddir, leaf, val)
        return self._arrays

    def predict(self, X: np.ndarray, prune_below: Optional[float] = None) -> np.ndarray:
        """Vectorised traversal: one pass per depth level over all rows.

        prune_below: if given, treat every split whose screened gain is below
        this threshold as a leaf — i.e. predict as the tree that would have
        been grown with screening threshold ``prune_below`` (the split chosen
        at each node does not depend on the threshold, only acceptance does).
        """
        assert self._binner is not None, "Call fit() or fit_gradients() first."
        X = np.asarray(X, dtype=np.float64)
        feat, thr, left, right, ddir, leaf, val = self._node_arrays()
        if prune_below is not None:
            leaf = leaf | (self._gain_array() < prune_below)
        if _nb.AVAILABLE and USE_NUMBA:
            return _nb.predict_tree(np.ascontiguousarray(X), False, feat, thr, feat,
                                    left, right, ddir, leaf, val)
        node = np.zeros(len(X), dtype=np.int64)
        rows = np.arange(len(X))
        active = ~leaf[node]
        while active.any():
            r, nd = rows[active], node[active]
            x = X[r, feat[nd]]
            # Must mirror Binner.transform (searchsorted side="right"):
            # x == threshold lands in the bin above split_bin → right child.
            # Binner treats NaN/±Inf as missing → default direction.
            missing = ~np.isfinite(x)
            go_right = np.where(missing, ddir[nd], x >= thr[nd])
            node[active] = np.where(go_right, right[nd], left[nd])
            active = ~leaf[node]
        return val[node]

    def predict_binned(self, X_binned: np.ndarray) -> np.ndarray:
        """Predict from already-binned features (same routing as training:
        bin > split_bin -> right, missing bin -> default direction)."""
        feat, _thr, left, right, ddir, leaf, val = self._node_arrays()
        pk = self.__dict__.get("_packed")
        if pk is not None:
            sbin = np.maximum(pk["ni"][:, 3], 0)
        else:
            sbin = np.zeros(len(leaf), np.int64)
            for nd in self._nodes:
                if not nd.is_leaf:
                    sbin[nd.node_id] = nd.split_bin
        if _nb.AVAILABLE and USE_NUMBA:
            return _nb.predict_tree(np.ascontiguousarray(X_binned), True, feat, _thr, sbin,
                                    left, right, ddir, leaf, val)
        node = np.zeros(len(X_binned), dtype=np.int64)
        rows = np.arange(len(X_binned))
        active = ~leaf[node]
        while active.any():
            r, nd = rows[active], node[active]
            x = X_binned[r, feat[nd]]
            go_right = np.where(x < 0, ddir[nd], x > sbin[nd])
            node[active] = np.where(go_right, right[nd], left[nd])
            active = ~leaf[node]
        return val[node]

    def split_stats(self) -> tuple[np.ndarray, np.ndarray]:
        """(feature, screened gain) of every split of the tree; features are
        column indices of the X given to the booster."""
        feat, _thr, _l, _r, _d, leaf, _v = self._node_arrays()
        gain = self._gain_array()
        inner = ~leaf
        return feat[inner].astype(np.int64), gain[inner].astype(np.float64)

    def _gain_array(self) -> np.ndarray:
        pk = self.__dict__.get("_packed")
        if pk is not None:
            return np.where(pk["ni"][:, 8] == 1, np.inf, pk["gain"])
        n = max(nd.node_id for nd in self._nodes) + 1
        gain = np.full(n, np.inf)
        for nd in self._nodes:
            if not nd.is_leaf:
                gain[nd.node_id] = nd.split_gain
        return gain

    def prune(self, threshold: float) -> "ScreeningTree":
        """Turn every split with screened gain < threshold into a leaf and drop
        the now-unreachable subtrees. The result equals the tree grown with
        screening threshold ``threshold`` (given the same gradients)."""
        by_id = {nd.node_id: nd for nd in self._nodes}
        kept, stack = [], [0]
        while stack:
            nd = by_id[stack.pop()]
            kept.append(nd)
            if nd.is_leaf:
                continue
            if nd.split_gain < threshold:
                nd.is_leaf = True
                nd.split_feature = nd.split_bin = nd.left_child = nd.right_child = -1
                nd.split_threshold = float("nan")
                continue
            stack += [nd.left_child, nd.right_child]
        self._nodes = sorted(kept, key=lambda nd: nd.node_id)
        self._arrays = None
        return self

    def make_noop(self) -> "ScreeningTree":
        """Collapse to a single leaf with value 0 (the tree contributes nothing)."""
        self.prune(float("inf"))
        self._nodes[0].leaf_value = 0.0
        self._arrays = None
        return self

    def _resolved_leaf_values(self) -> np.ndarray:
        """Value per original node id of the leaf it ends in after prune()."""
        pk = self.__dict__.get("_packed")
        if pk is not None:                   # never pruned: every node is its own
            return pk["val"].astype(np.float32)
        M = len(self._parent)
        is_leaf = np.zeros(M, bool); val = np.zeros(M, np.float32)
        for nd in self._nodes:
            is_leaf[nd.node_id] = nd.is_leaf; val[nd.node_id] = nd.leaf_value
        res = np.arange(M)
        for i in range(1, M):            # parents have smaller ids (BFS order)
            if is_leaf[res[self._parent[i]]]:
                res[i] = res[self._parent[i]]
        return val[res]

    def train_predictions(self, n_samples: int) -> np.ndarray:
        """Leaf values for the training rows, from the routing done during fit
        (no re-traversal; identical to predict(X_train) by construction).
        Honours prune(): rows of a pruned subtree get the new leaf's value."""
        assert self._train_leaf_of is not None, "training state was released"
        leaf_of = self._train_leaf_of
        if not isinstance(leaf_of, np.ndarray):
            leaf_of = leaf_of.cpu().numpy()
        return self._resolved_leaf_values()[leaf_of]

    def train_predictions_gpu(self):
        """As train_predictions, as a CUDA tensor (cuda mode only)."""
        import torch
        vals = torch.from_numpy(self._resolved_leaf_values()).to(self._train_leaf_of.device)
        return vals[self._train_leaf_of]

    def __getstate__(self):
        """Pickle without caches (_arrays is rebuilt from _packed / _nodes on
        first use) and without GPU tensors."""
        st = self.__dict__.copy()
        st["_arrays"] = None
        for k in ("_X_gpu", "_g_gpu", "_h_gpu", "_y_gpu"):
            if k in st:
                st[k] = None
        return st

    def release_train_state(self) -> None:
        """Drop the per-training-row routing (O(N) memory per tree); after
        this only predict() is available. Called by ScreeningBooster."""
        self._train_leaf_of = None
        self._X_gpu = None

    # ------------------------------------------------------------------ #
    # Properties                                                           #
    # ------------------------------------------------------------------ #

    @property
    def diagnostics(self) -> Optional[ScreeningDiagnostics]:
        return self._diagnostics

    @property
    def n_leaves(self) -> int:
        pk = self.__dict__.get("_packed")
        if pk is not None:
            return int((pk["ni"][:, 8] == 1).sum())
        return sum(1 for n in self._nodes if n.is_leaf)

    @property
    def n_nodes(self) -> int:
        pk = self.__dict__.get("_packed")
        if pk is not None:
            return len(pk["ni"])
        return len(self._nodes)

    def depth(self) -> int:
        pk = self.__dict__.get("_packed")
        if pk is not None:
            return int(pk["ni"][:, 0].max())
        return max(n.depth for n in self._nodes) if self._nodes else 0
