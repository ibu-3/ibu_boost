"""Compiled CPU kernels (numba) for ScreeningTree growth.

Optional: if numba is not installed (or IBU_BOOST_NO_NUMBA=1), ScreeningTree
uses the NumPy path. The NumPy path's per-node cost is dominated by the fixed
overhead of dozens of small array calls; these kernels do the same work in one
pass per node.

hist_rows reproduces the NumPy histograms bit for bit (sequential float64
accumulation in row order, rounded to float32). evaluate_nodes does the
split search in float64 instead of float32, so selections can differ from the
NumPy path where two candidates tie to float32 precision.
"""

from __future__ import annotations

import os

import numpy as np

AVAILABLE = False
if os.environ.get("IBU_BOOST_NO_NUMBA", "") not in ("1", "true", "True"):
    try:
        import numba as _numba
        AVAILABLE = True
    except ImportError:  # pragma: no cover
        AVAILABLE = False

if AVAILABLE:
    njit = _numba.njit(cache=True, nogil=True)

    @njit
    def hist_rows(X, g, h, sel, lab, K, B):
        """Raw G / H / count histograms [3, K, F, B] (float64 holding float32
        values) of rows ``sel`` (X row ids) with node slots ``lab``.
        Missing bins (< 0) are skipped."""
        F = X.shape[1]
        acc = np.zeros((3, K, F, B))
        for i in range(sel.shape[0]):
            r = sel[i]
            k = lab[i]
            gi = np.float64(g[r])
            hi = np.float64(h[r])
            for f in range(F):
                b = X[r, f]
                if b >= 0:
                    acc[0, k, f, b] += gi
                    acc[1, k, f, b] += hi
                    acc[2, k, f, b] += 1.0
        return acc.astype(np.float32).astype(np.float64)

    @njit
    def _eval_one(rG, rH, rC, n, Gt, Ht, ak, ck, bk, lam, tau, log_r,
                  chi2, msl, any_missing, buf, out, k):
        """Best screened split of one node from its raw histograms [F, B];
        writes the 11 outputs of evaluate_nodes to out[:, k]."""
        F, B = rG.shape
        best_key = -np.inf
        bf = -1; bb = -1; bdd = 0; bnl = 0.0; brho = 0.0
        nacc = 0
        rmax = 0.0
        rsum = 0.0
        for f in range(F):
            sC = 0.0; sG = 0.0; sH = 0.0
            for b in range(B):
                sC += rC[f, b]; sG += rG[f, b]; sH += rH[f, b]
            Cm = 0.0; Gm = 0.0; Hm = 0.0
            if any_missing:
                Cm = n - sC
                if Cm < 0.5:
                    Cm = 0.0
                else:
                    Gm = ak * ((Gt - sG) - ck * Cm)
                    Hm = bk * (Ht - sH)
            miss = Cm > 0.0
            GT = ak * (sG - ck * sC)
            HT = bk * sH
            CT = sC
            parent = GT * GT / (HT + lam)
            scale = 1.0 if chi2 else 1.0 / max(HT, 1.0)
            GL = 0.0; HL = 0.0; CL = 0.0
            for b in range(B - 1):
                GL += ak * (rG[f, b] - ck * rC[f, b])
                HL += bk * rH[f, b]
                CL += rC[f, b]
                GR = GT - GL; HR = HT - HL; CR = CT - CL
                gA = -np.inf
                if CL + Cm >= msl and CR >= msl:
                    gA = ((GL + Gm) ** 2 / (HL + Hm + lam)
                          + GR * GR / (HR + lam) - parent)
                gB = -np.inf
                dd = 0
                if miss:
                    if CL >= msl and CR + Cm >= msl:
                        gB = (GL * GL / (HL + lam)
                              + (GR + Gm) ** 2 / (HR + Hm + lam) - parent)
                    if gB > gA:
                        dd = 1
                key = (gB if dd == 1 else gA) * scale
                if not np.isfinite(key):
                    continue
                rho = 0.0
                if key > 0.0:
                    q = np.exp(min(log_r - key / tau, 50.0))
                    if q < 1.0:
                        rho = (1.0 - q) ** 2
                        buf[nacc] = rho
                        nacc += 1
                        rsum += rho
                        if rho > rmax:
                            rmax = rho
                if key > best_key:
                    best_key = key
                    bf = f; bb = b; bdd = dd
                    bnl = CL + (Cm if dd == 0 else 0.0)
                    brho = rho
        out[0, k] = max(bf, 0); out[1, k] = max(bb, 0)
        out[2, k] = max(best_key, 0.0) if bf >= 0 else 0.0
        out[3, k] = bdd; out[4, k] = bnl
        out[5, k] = 1.0 if brho > 0.0 else 0.0
        out[6, k] = brho
        out[7, k] = nacc
        out[8, k] = rmax
        out[9, k] = rsum / nacc if nacc > 0 else np.nan
        out[10, k] = np.median(buf[:nacc]) if nacc > 0 else np.nan

    @njit
    def evaluate_nodes(rG, rH, rC, nk, Gk, Hk, a, c, bsc, lam, tau, log_r,
                       chi2, msl, any_missing):
        """Best screened split of each node from raw histograms [K, F, B].

        Per node k the gradients are normalised affinely (g' = a (g - c),
        h' = b h, applied to the histograms); missing stats are node total
        minus the bins. For every (feature, bin) both missing directions are
        tried (if the feature has missing rows), candidates leaving fewer than
        ``msl`` rows on a side are excluded, and the candidate with the
        largest (normalised) gain is chosen (first in (feature, bin) order on
        ties). rho = (1 - r exp(-x / tau))^2 decides acceptance.

        Returns float64 arrays [K]: feat, bin, gain, dd, n_left, accepted,
        best_rho, n_acc, rho_max, rho_mean, rho_median.
        """
        K, F, B = rG.shape
        out = np.zeros((11, K))
        buf = np.empty(F * B)
        for k in range(K):
            _eval_one(rG[k], rH[k], rC[k], nk[k], Gk[k], Hk[k], a[k], c[k], bsc[k],
                      lam, tau, log_r, chi2, msl, any_missing, buf, out, k)
        return out

    @njit
    def _norm(mode, n, G, H, Q, GG):
        """Per-node affine normalisation (a, c, b): g' = a (g - c), h' = b h.
        mode 0: boosting, "weighted"; 1: boosting, "centered"; 2: standalone."""
        if mode == 2:
            return 1.0, G / n, 1.0
        hm = H / n + 1e-8
        b = 1.0 / hm
        if mode == 0:
            hsum = H / hm
            mu = G / (hsum + 1e-12)
            r2 = hm * Q - 2.0 * mu * G + mu * mu * hsum
            a = 1.0 / (np.sqrt(max(r2, 0.0) / n) + 1e-8)
            return a, 0.0, b
        c = G / n
        a = 1.0 / (np.sqrt(max(GG / n - c * c, 0.0)) + 1e-8)
        return a, c, b

    @njit
    def _hist_seg(X, g, h, idx, st, en, dst):
        """dst[3, F, B] <- raw histograms of rows idx[st:en] (float32-rounded,
        as hist_rows)."""
        F = X.shape[1]
        dst[:] = 0.0
        for i in range(st, en):
            r = idx[i]
            gi = np.float64(g[r]); hi = np.float64(h[r])
            for f in range(F):
                b = X[r, f]
                if b >= 0:
                    dst[0, f, b] += gi
                    dst[1, f, b] += hi
                    dst[2, f, b] += 1.0
        for t in range(3):
            for f in range(F):
                for b in range(dst.shape[2]):
                    dst[t, f, b] = np.float64(np.float32(dst[t, f, b]))

    @njit
    def grow_leafwise(X, g, h, max_leaves, max_depth, msl, lam, tau, log_r,
                      chi2, any_missing, mode, y_offset, pool):
        """Best-first growth of one tree, entirely compiled.

        Same algorithm and arithmetic as ScreeningTree._grow(growth="leafwise")
        with the numba kernels (rows kept in sorted order per node, sequential
        sums, float32-rounded histograms, smaller-child histogram +
        subtraction), so the result is bit-identical to that path.

        pool: float64 [max_leaves + 1, 3, F, B] scratch for histograms.

        Returns (ni [M, 9] int64: depth, n, feat, bin, dd, left, right, parent,
        is_leaf; nf [M, 2]: leaf_value, gain; M; leaf_of [N];
        diag [D, 7]: node, n_acc, rho_max, rho_mean, rho_median, split_found,
        evaluated; D).
        """
        N, F = X.shape
        B = pool.shape[3]
        maxM = 2 * max_leaves + 1
        ni = np.zeros((maxM, 9), np.int64)
        nf = np.zeros((maxM, 2))
        ni[:, 2:8] = -1
        nf[:, 1] = np.nan
        sums = np.zeros((maxM, 5))          # n, G, H, sum g^2/h, sum g^2
        seg = np.zeros((maxM, 2), np.int64)
        slot = np.full(maxM, -1, np.int64)
        free = np.arange(pool.shape[0])[::-1].copy()
        nfree = pool.shape[0]
        # candidate split per node: feat, bin, dd, gain, n_left, prio, ok
        cand = np.zeros((maxM, 7))
        in_front = np.zeros(maxM, np.bool_)
        front_order = np.full(maxM, -1, np.int64)
        nfront = 0
        diag = np.zeros((maxM, 7))
        dpos = np.full(maxM, -1, np.int64)
        D = 0
        out = np.zeros((11, 2))
        buf = np.empty(F * B)
        idx = np.arange(N)
        tmp = np.empty(N, np.int64)


        # root
        M = 1
        seg[0, 0] = 0; seg[0, 1] = N
        for i in range(N):
            gi = np.float64(g[i]); hi = np.float64(h[i])
            sums[0, 0] += 1.0; sums[0, 1] += gi; sums[0, 2] += hi
            sums[0, 3] += gi * gi / max(hi, 1e-12); sums[0, 4] += gi * gi
        nfree -= 1; slot[0] = free[nfree]
        _hist_seg(X, g, h, idx, 0, N, pool[slot[0]])

        pending = np.zeros(2, np.int64)
        pending[0] = 0
        npend = 1
        n_leaves = 1
        while True:
            # --- set leaf values + consider the pending nodes (root, or L, R)
            for j in range(npend):
                nd = pending[j]
                n = sums[nd, 0]
                ni[nd, 1] = np.int64(np.round(n))
                if mode == 2:
                    nf[nd, 0] = y_offset + sums[nd, 1] / max(n, 1.0)
                else:
                    nf[nd, 0] = -sums[nd, 1] / (sums[nd, 2] + lam)
            ncand = 0
            cidx = np.zeros(2, np.int64)
            for j in range(npend):
                nd = pending[j]
                if ni[nd, 0] < max_depth and ni[nd, 1] >= 2 * msl:
                    cidx[ncand] = nd; ncand += 1
                else:
                    ni[nd, 8] = 1
                    diag[D, 0] = nd; diag[D, 3] = np.nan; diag[D, 4] = np.nan
                    dpos[nd] = D; D += 1
                    if slot[nd] >= 0:
                        free[nfree] = slot[nd]; nfree += 1; slot[nd] = -1
            for j in range(ncand):
                nd = cidx[j]
                n, G, H, Q, GG = sums[nd, 0], sums[nd, 1], sums[nd, 2], sums[nd, 3], sums[nd, 4]
                a, c, b = _norm(mode, n, G, H, Q, GG)
                P = pool[slot[nd]]
                _eval_one(P[0], P[1], P[2], n, G, H, a, c, b, lam, tau, log_r,
                          chi2, msl, any_missing, buf, out, j)
                acc = out[5, j] > 0.0
                diag[D, 0] = nd; diag[D, 1] = out[7, j]; diag[D, 2] = out[8, j]
                diag[D, 3] = out[9, j]; diag[D, 4] = out[10, j]
                diag[D, 5] = 1.0 if acc else 0.0; diag[D, 6] = 1.0
                dpos[nd] = D; D += 1
                n_l = np.int64(np.round(out[4, j])); n_r = ni[nd, 1] - n_l
                if acc and n_l >= msl and n_r >= msl:
                    cand[nd, 0] = out[0, j]; cand[nd, 1] = out[1, j]; cand[nd, 2] = out[3, j]
                    cand[nd, 3] = out[2, j]; cand[nd, 4] = n_l
                    cand[nd, 5] = out[2, j] * b / (a * a)
                    in_front[nd] = True
                    front_order[nfront] = nd; nfront += 1
                else:
                    ni[nd, 8] = 1
                    free[nfree] = slot[nd]; nfree += 1; slot[nd] = -1

            if n_leaves >= max_leaves:
                break
            # --- pick the frontier node with the largest priority
            best = -1
            bp = -np.inf
            for j in range(nfront):
                nd = front_order[j]
                if in_front[nd] and (best < 0 or cand[nd, 5] > bp):
                    best = nd; bp = cand[nd, 5]
            if best < 0:
                break
            p = best
            in_front[p] = False
            f = np.int64(cand[p, 0]); bn = np.int64(cand[p, 1]); dd = np.int64(cand[p, 2])
            ni[p, 2] = f; ni[p, 3] = bn; ni[p, 4] = dd; nf[p, 1] = cand[p, 3]
            L = M; R = M + 1; M += 2
            ni[p, 5] = L; ni[p, 6] = R
            ni[L, 7] = p; ni[R, 7] = p
            ni[L, 0] = ni[p, 0] + 1; ni[R, 0] = ni[p, 0] + 1
            n_leaves += 1
            # --- stable partition of p's rows, child sums in row order
            st, en = seg[p, 0], seg[p, 1]
            nl = 0; nr = 0
            for i in range(st, en):
                r = idx[i]
                x = X[r, f]
                gi = np.float64(g[r]); hi = np.float64(h[r])
                if (x > bn) or (x < 0 and dd == 1):
                    tmp[nr] = r; nr += 1
                    s = sums[R]
                else:
                    idx[st + nl] = r; nl += 1
                    s = sums[L]
                s[0] += 1.0; s[1] += gi; s[2] += hi
                s[3] += gi * gi / max(hi, 1e-12); s[4] += gi * gi
            for i in range(nr):
                idx[st + nl + i] = tmp[i]
            seg[L, 0] = st; seg[L, 1] = st + nl
            seg[R, 0] = st + nl; seg[R, 1] = en
            nL = np.int64(np.round(sums[L, 0])); nR = np.int64(np.round(sums[R, 0]))
            # --- children's histograms: smaller one built, larger = parent - smaller
            spl_L = ni[L, 0] < max_depth and nL >= 2 * msl
            spl_R = ni[R, 0] < max_depth and nR >= 2 * msl
            ps = slot[p]; slot[p] = -1
            if spl_L or spl_R:
                if nL <= nR:
                    sm = L; lg = R
                else:
                    sm = R; lg = L
                nfree -= 1; ss = free[nfree]
                _hist_seg(X, g, h, idx, seg[sm, 0], seg[sm, 1], pool[ss])
                PP = pool[ps]; SS = pool[ss]
                for f2 in range(F):
                    for b2 in range(B):
                        PP[0, f2, b2] -= SS[0, f2, b2]
                        PP[1, f2, b2] -= SS[1, f2, b2]
                        PP[2, f2, b2] -= SS[2, f2, b2]
                        if PP[2, f2, b2] < 0.5:
                            PP[0, f2, b2] = 0.0; PP[1, f2, b2] = 0.0; PP[2, f2, b2] = 0.0
                slot[sm] = ss; slot[lg] = ps
            else:
                free[nfree] = ps; nfree += 1
            pending[0] = L; pending[1] = R; npend = 2

        for j in range(nfront):            # accepted but never expanded
            nd = front_order[j]
            if in_front[nd]:
                ni[nd, 8] = 1
                diag[dpos[nd], 5] = 0.0
        leaf_of = np.empty(N, np.int64)
        for nd in range(M):
            if ni[nd, 8] == 1:
                for i in range(seg[nd, 0], seg[nd, 1]):
                    leaf_of[idx[i]] = nd
        return ni[:M], nf[:M], leaf_of, diag[:D]

    @njit
    def _traverse(X, binned, feat, thr, sbin, lch, rch, ddir, leaf, val, out):
        for i in range(X.shape[0]):
            nd = 0
            while not leaf[nd]:
                x = X[i, feat[nd]]
                if binned:
                    go_right = ddir[nd] if x < 0 else x > sbin[nd]
                else:
                    go_right = ddir[nd] if not np.isfinite(x) else x >= thr[nd]
                nd = rch[nd] if go_right else lch[nd]
            out[i] = val[nd]

    @njit
    def predict_tree(X, binned, feat, thr, sbin, lch, rch, ddir, leaf, val):
        """Per-row traversal of one tree. binned: X holds bin ids (bin >
        split_bin -> right, bin < 0 missing); else raw values (x >= threshold
        -> right, non-finite missing). Mirrors ScreeningTree.predict /
        predict_binned."""
        out = np.empty(X.shape[0], np.float32)
        _traverse(X, binned, feat, thr, sbin, lch, rch, ddir, leaf, val, out)
        return out
