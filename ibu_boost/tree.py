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
from .diagnostics import NodeDiagnostics, ScreeningDiagnostics
from .screening_split import (
    ScreeningParams,
    build_all_histograms_numpy,
    screening_split_numpy,
)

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
    """

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_leaf: int = 20,
        num_bins: int = 255,
        params: Optional[ScreeningParams] = None,
        device: str = "cpu",
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.num_bins = num_bins
        self.params = params if params is not None else ScreeningParams()
        self._device = device

        self._binner: Optional[Binner] = None
        self._nodes: list[_Node] = []
        self._diagnostics: Optional[ScreeningDiagnostics] = None
        self._X_gpu = None   # pre-loaded CUDA tensor (int32 binned X)
        self._g_gpu = None   # pre-loaded CUDA tensor (float32 raw gradients)
        self._h_gpu = None   # pre-loaded CUDA tensor (float32 raw hessians)
        self._y_gpu = None   # pre-loaded CUDA tensor (float32 targets, standalone)
        self._mode: str = "standalone"   # "standalone" | "boosting"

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
            leaf_of = np.zeros(N, dtype=np.int64)

            def node_sums(lo, K):
                M = lo + K
                cols = [np.bincount(leaf_of, minlength=M).astype(np.float64)]
                cols += [np.bincount(leaf_of, weights=w, minlength=M) for w in weights]
                return np.stack(cols)[:, lo:]

            def build_hist(slot_of_node, K):
                slot = slot_of_node[leaf_of]
                sel = np.flatnonzero(slot >= 0)
                hG, hH, hC, *_ = build_all_histograms_numpy(
                    X[sel], g[sel], h[sel], slot[sel], K, B)
                return np.stack([hG, hH, hC]).astype(np.float64)

            def to_dev(*arrays):
                return tuple(np.asarray(a, dtype=np.float64) for a in arrays)

        root = _Node(node_id=0, depth=0, n_samples=N)
        self._nodes = [root]
        parent = [-1]
        self._arrays = None
        self._diagnostics = ScreeningDiagnostics()
        n_cand = int((B - 1) * F)

        def leaf_diag(nd):
            self._diagnostics.nodes.append(NodeDiagnostics(
                node_id=nd.node_id, depth=nd.depth, n_samples=nd.n_samples,
                n_candidates=0, n_accepted=0, accept_rate=0.0,
                rho_max=0.0, rho_mean=float("nan"), rho_median=float("nan"),
                split_found=False,
            ))

        level = [root]
        raw, raw_pos = None, {}           # raw [3, K, F, B] hist of splittable nodes
        while level:
            lo = level[0].node_id                 # a level's ids are contiguous
            S = node_sums(lo, len(level))         # rows: n, G, H, Σg²/h, Σg²
            cand = []
            for nd in level:
                n, G, H = S[0, nd.node_id - lo], S[1, nd.node_id - lo], S[2, nd.node_id - lo]
                nd.n_samples = int(round(n))
                nd.leaf_value = (float(-G / (H + lam)) if boosting
                                 else float(self._y_offset + G / max(n, 1.0)))
                if nd.depth >= self.max_depth or nd.n_samples < 2 * msl:
                    nd.is_leaf = True
                    leaf_diag(nd)
                else:
                    cand.append(nd)
            if not cand:
                break

            if raw is None:                               # root
                raw = build_hist(np.array([0], np.int64), 1)
                raw_pos = {0: 0}
            sel = [raw_pos[nd.node_id] for nd in cand]
            if sel != list(range(raw.shape[1])):
                raw = raw[:, sel]
            K = len(cand)
            ids = [nd.node_id - lo for nd in cand]
            nk, Gk, Hk, Qk, GGk = (S[j, ids] for j in range(5))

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

            rG, rH, rC = raw[0], raw[1], raw[2]
            nk_, Gk_, Hk_, a_, c_, b_ = to_dev(nk, Gk, Hk, a, c, b)
            Cm = nk_[:, None] - rC.sum(-1)
            no_miss = Cm < 0.5
            Gm = Gk_[:, None] - rG.sum(-1)
            Hm = Hk_[:, None] - rH.sum(-1)
            Gm[no_miss] = 0.0; Hm[no_miss] = 0.0; Cm[no_miss] = 0.0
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
                rho_full = None
            else:
                out = screening_split_numpy(
                    hG.astype(np.float32), hH.astype(np.float32), self.params,
                    Gm.astype(np.float32), Hm.astype(np.float32),
                    hist_C=rC.astype(np.float32), C_miss=Cm.astype(np.float32),
                    min_child=msl)
                feat_h = out["best_feat"]; bin_h = out["best_bin"]; gain_h = out["best_gain"]
                acc_h = out["accepted_mask"]; dd_h = out["best_default_dir"]
                rho_h = out["best_rho"]; rho_full = out.get("rho")
                ar = np.arange(K)
                bf = np.maximum(feat_h, 0).astype(np.int64); bb = np.maximum(bin_h, 0).astype(np.int64)
                nl_h = (np.cumsum(rC[ar, bf], axis=1)[ar, bb]
                        + Cm[ar, bf] * (dd_h == 0))

            # ---- apply splits (host) ------------------------------------
            next_level, pairs = [], []
            for i, nd in enumerate(cand):
                rho_flat = (np.asarray(rho_full[i]).ravel() if rho_full is not None
                            else np.array([float(rho_h[i])]))
                accepted_vals = rho_flat[rho_flat > 0.0]
                n_acc = len(accepted_vals)
                self._diagnostics.nodes.append(NodeDiagnostics(
                    node_id=nd.node_id, depth=nd.depth, n_samples=nd.n_samples,
                    n_candidates=n_cand, n_accepted=n_acc,
                    accept_rate=n_acc / n_cand if n_cand > 0 else 0.0,
                    rho_max=float(rho_flat.max()),
                    rho_mean=float(accepted_vals.mean()) if n_acc > 0 else float("nan"),
                    rho_median=float(np.median(accepted_vals)) if n_acc > 0 else float("nan"),
                    split_found=bool(acc_h[i]),
                ))
                n_l = int(round(float(nl_h[i]))); n_r = nd.n_samples - n_l
                if not acc_h[i] or n_l < msl or n_r < msl:
                    nd.is_leaf = True
                    continue
                nd.split_feature = int(feat_h[i])
                nd.split_bin = int(bin_h[i])
                nd.split_threshold = self._binner.threshold(nd.split_feature, nd.split_bin)
                nd.default_dir = int(dd_h[i])
                nd.split_gain = float(gain_h[i])
                L = _Node(len(self._nodes), nd.depth + 1, n_samples=n_l)
                R = _Node(len(self._nodes) + 1, nd.depth + 1, n_samples=n_r)
                nd.left_child, nd.right_child = L.node_id, R.node_id
                self._nodes += [L, R]
                parent += [nd.node_id, nd.node_id]
                next_level += [L, R]
                pairs.append((i, L, R))
            if not pairs:
                break

            # ---- route rows ----------------------------------------------
            M = len(self._nodes)
            feat_of = np.zeros(M, np.int64); bin_of = np.zeros(M, np.int64)
            dd_of = np.zeros(M, bool); left_of = np.full(M, -1, np.int64)
            for _, L, _R in pairs:
                p = self._nodes[parent[L.node_id]]
                feat_of[p.node_id] = p.split_feature; bin_of[p.node_id] = p.split_bin
                dd_of[p.node_id] = p.default_dir == 1; left_of[p.node_id] = L.node_id
            if cuda:
                tab = torch.from_numpy(np.stack([left_of, feat_of, bin_of, dd_of])).to(dev)
                lt, ft, bt, dt = tab[:, leaf_of]
                x = X.gather(1, ft[:, None]).squeeze(1)
                right = (x > bt) | ((x < 0) & (dt > 0))
                leaf_of = torch.where(lt >= 0, lt + right.long(), leaf_of)
            else:
                rows = np.flatnonzero(left_of[leaf_of] >= 0)
                lo = leaf_of[rows]
                x = X[rows, feat_of[lo]]
                right = (x > bin_of[lo]) | ((x < 0) & dd_of[lo])
                leaf_of[rows] = left_of[lo] + right

            # ---- histograms for the next level: smaller child + subtraction
            splittable = {nd.node_id for nd in next_level
                          if nd.depth < self.max_depth and nd.n_samples >= 2 * msl}
            slot_of = np.full(M, -1, np.int64)
            jobs = []
            for i, L, R in pairs:
                if L.node_id in splittable or R.node_id in splittable:
                    small, large = (L, R) if L.n_samples <= R.n_samples else (R, L)
                    slot_of[small.node_id] = len(jobs)
                    jobs.append((i, small, large))
            if jobs:
                small_raw = build_hist(slot_of, len(jobs))
                parts, raw_pos = [], {}
                for j, (i, small, large) in enumerate(jobs):
                    for nd, part in ((small, small_raw[:, j]), (large, raw[:, i] - small_raw[:, j])):
                        if nd.node_id in splittable:
                            raw_pos[nd.node_id] = len(parts)
                            parts.append(part)
                raw = torch.stack(parts, 1) if cuda else np.stack(parts, 1)
                empty = raw[2] < 0.5
                raw[0][empty] = 0.0; raw[1][empty] = 0.0; raw[2][empty] = 0.0
            else:
                raw, raw_pos = None, {}
            level = next_level

        self._parent = np.asarray(parent, dtype=np.int64)
        self._train_leaf_of = leaf_of      # NumPy, or CUDA tensor in cuda mode

    # ------------------------------------------------------------------ #
    # Predict                                                              #
    # ------------------------------------------------------------------ #

    def _node_arrays(self):
        """Flatten the node list into arrays indexed by node_id (cached)."""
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

    def _gain_array(self) -> np.ndarray:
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
        return sum(1 for n in self._nodes if n.is_leaf)

    @property
    def n_nodes(self) -> int:
        return len(self._nodes)

    def depth(self) -> int:
        return max(n.depth for n in self._nodes) if self._nodes else 0
