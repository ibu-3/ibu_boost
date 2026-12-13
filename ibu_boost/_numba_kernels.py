"""Compiled CPU kernels (numba) for ScreeningTree growth.

Optional: if numba is not installed (or IBU_BOOST_NO_NUMBA=1), ScreeningTree
uses the NumPy path. The NumPy path's per-node cost is dominated by the fixed
overhead of dozens of small array calls; these kernels do the same work in one
pass per node.

Histograms are accumulated in float64 (the NumPy path rounds them to
float32) and the split search runs in float64 (NumPy path: float32), so
selections can differ from the NumPy path where two candidates are equal to
float32 precision. The compiled leaf-wise grower and the Python loop over
these kernels give bit-identical trees.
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
    # error_model='numpy': x / 0 gives inf / nan (handled) instead of a
    # per-division exception check, which also blocks vectorisation
    njit = _numba.njit(cache=True, nogil=True, error_model="numpy")

    @njit
    def hist_rows(X, g, h, sel, lab, K, B):
        """Raw G / H / count histograms [3, K, F, B] (float64, sequential
        accumulation in row order) of rows ``sel`` (X row ids) with node
        slots ``lab``. Missing bins (< 0) are skipped."""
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
        return acc

    @njit
    def _eval_feature(Hf, n, Gt, Ht, ak, ck, bk, lam, tau, log_r, half_t,
                      chi2, msl, any_missing, buf, boff, full_diag, work, iwork, res):
        """Best candidate of one feature (Hf [B, 3]: G, H, count). Writes
        res = (best key or -inf, bin, default dir, n_left, n_accepted,
        max accepted key (light) / max rho (full_diag), sum of rho (full_diag)).
        With full_diag the positive rho values go to buf[boff:].
        work: float64 scratch [6, B]; iwork: int64 scratch [B + 1]."""
        B = Hf.shape[0]
        PG = work[0]; PH = work[1]; PC = work[2]; KEY = work[3]; DD = work[4]
        REP = iwork            # representative candidate bins
        res[0] = -np.inf; res[1] = 0.0; res[2] = 0.0; res[3] = 0.0
        res[4] = 0.0; res[5] = -np.inf if not full_diag else 0.0; res[6] = 0.0
        sG = 0.0; sH = 0.0; sC = 0.0
        for b in range(B):
            sG += Hf[b, 0]; sH += Hf[b, 1]; sC += Hf[b, 2]
            PG[b] = sG; PH[b] = sH; PC[b] = sC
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
        # candidates that can satisfy min_child form a contiguous range
        # (the left count only grows): [lo, hi]
        lo = 0
        while lo < B - 1 and PC[lo] + Cm < msl:
            lo += 1
        hi = B - 2
        while hi >= lo and CT - PC[hi] + Cm < msl:
            hi -= 1
        if hi < lo:
            return
        # An empty bin splits like the candidate before it (identical prefix
        # sums -> identical gain): evaluate one representative per run, lo
        # and every non-empty bin after it; REP[j] runs to REP[j + 1].
        nrep = 1
        REP[0] = lo
        for b in range(lo + 1, hi + 1):
            if Hf[b, 2] != 0.0:
                REP[nrep] = b
                nrep += 1
        REP[nrep] = hi + 1
        if miss:
            for j in range(nrep):
                b = REP[j]
                GL = ak * (PG[b] - ck * PC[b]); HL = bk * PH[b]; CL = PC[b]
                GR = GT - GL; HR = HT - HL; CR = CT - CL
                gA = (GL + Gm) ** 2 / (HL + Hm + lam) + GR * GR / (HR + lam) - parent
                gB = GL * GL / (HL + lam) + (GR + Gm) ** 2 / (HR + Hm + lam) - parent
                okA = (CL + Cm >= msl) & (CR >= msl)
                okB = (CL >= msl) & (CR + Cm >= msl)
                gA = gA if okA else -np.inf
                gB = gB if okB else -np.inf
                useB = gB > gA
                DD[j] = 1.0 if useB else 0.0
                kk = (gB if useB else gA) * scale
                KEY[j] = kk if kk < np.inf else -np.inf     # NaN / +inf -> never
        else:
            for j in range(nrep):
                b = REP[j]
                GL = ak * (PG[b] - ck * PC[b]); HL = bk * PH[b]
                GR = GT - GL; DL = HL + lam; DR = HT - HL + lam
                # GL^2/DL + GR^2/DR with a single division
                kk = ((GL * GL * DR + GR * GR * DL) / (DL * DR) - parent) * scale
                KEY[j] = kk if kk < np.inf else -np.inf
        best = -np.inf
        nacc = 0
        kmax = -np.inf
        rmax = 0.0
        rsum = 0.0
        for j in range(nrep):
            key = KEY[j]
            if key > half_t:     # rho > 0 needs key > tau ln r
                x = log_r - key / tau
                if full_diag:
                    q = np.exp(min(x, 50.0))
                    if q < 1.0:
                        rho = (1.0 - q) ** 2
                        for _ in range(REP[j + 1] - REP[j]):     # one per candidate
                            buf[boff + nacc] = rho
                            nacc += 1
                            rsum += rho
                        if rho > rmax:
                            rmax = rho
                # rho > 0 <=> exp(x) < 1; exp is only needed near x = 0
                elif x < -1e-6 or (x <= 0.0 and np.exp(x) < 1.0):
                    nacc += REP[j + 1] - REP[j]
                    if key > kmax:
                        kmax = key
            if key > best:
                best = key
                b = REP[j]
                dd = 1 if (miss and DD[j] > 0.5) else 0
                res[0] = key; res[1] = b; res[2] = dd
                res[3] = PC[b] + (Cm if dd == 0 else 0.0)
        res[4] = nacc
        res[5] = rmax if full_diag else kmax
        res[6] = rsum

    @njit
    def _eval_finish(FRES, F, tau, log_r, half_t, full_diag, buf, out, k):
        """Combine per-feature results (feature order; first strict maximum,
        i.e. the first (feature, bin) in order on ties) into out[:, k]."""
        best_key = -np.inf
        bf = -1; bb = 0; bdd = 0; bnl = 0.0
        nacc = 0; kmax = -np.inf; rmax = 0.0; rsum = 0.0
        for f in range(F):
            if FRES[f, 0] > best_key:
                best_key = FRES[f, 0]; bf = f
                bb = int(FRES[f, 1]); bdd = int(FRES[f, 2]); bnl = FRES[f, 3]
            nacc += int(FRES[f, 4])
            if full_diag:
                rmax = max(rmax, FRES[f, 5]); rsum += FRES[f, 6]
            elif FRES[f, 5] > kmax:
                kmax = FRES[f, 5]
        brho = 0.0
        if bf >= 0 and best_key > half_t:
            q = np.exp(min(log_r - best_key / tau, 50.0))
            if q < 1.0:
                brho = (1.0 - q) ** 2
        if not full_diag and nacc > 0:   # rho is monotone in the gain
            q = np.exp(min(log_r - kmax / tau, 50.0))
            rmax = (1.0 - q) ** 2
        out[0, k] = max(bf, 0); out[1, k] = bb
        out[2, k] = max(best_key, 0.0) if bf >= 0 else 0.0
        out[3, k] = bdd; out[4, k] = bnl
        out[5, k] = 1.0 if brho > 0.0 else 0.0
        out[6, k] = brho
        out[7, k] = nacc
        out[8, k] = rmax
        out[9, k] = rsum / nacc if (nacc > 0 and full_diag) else np.nan
        out[10, k] = np.median(buf[:nacc]) if (nacc > 0 and full_diag) else np.nan

    @njit
    def _eval_one(Hs, n, Gt, Ht, ak, ck, bk, lam, tau, log_r,
                  chi2, msl, any_missing, buf, out, k, work, iwork, full_diag, FRES):
        """Best screened split of one node from its raw histogram Hs [F, B, 3]
        (G, H, count interleaved); writes the 11 outputs of evaluate_nodes to
        out[:, k]. work: float64 scratch [6, B]; iwork: int64 scratch [B + 1];
        FRES: float64 scratch [F, 7].
        full_diag: also compute the mean / median of the positive rho values
        (exp per accepted candidate + a median; otherwise they are NaN).
        n_accepted and rho_max are exact either way."""
        F = Hs.shape[0]
        thr = tau * log_r
        half_t = 0.5 * thr if thr > 0.0 else 0.0
        boff = 0
        for f in range(F):
            _eval_feature(Hs[f], n, Gt, Ht, ak, ck, bk, lam, tau, log_r, half_t,
                          chi2, msl, any_missing, buf, boff, full_diag, work, iwork, FRES[f])
            boff += int(FRES[f, 4])
        _eval_finish(FRES, F, tau, log_r, half_t, full_diag, buf, out, k)

    @njit
    def evaluate_nodes(rG, rH, rC, nk, Gk, Hk, a, c, bsc, lam, tau, log_r,
                       chi2, msl, any_missing, full_diag):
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
        work = np.empty((6, B))
        iwork = np.empty(B + 1, np.int64)
        FRES = np.empty((F, 7))
        Hs = np.empty((F, B, 3))
        for k in range(K):
            for f in range(F):
                for b in range(B):
                    Hs[f, b, 0] = rG[k, f, b]; Hs[f, b, 1] = rH[k, f, b]; Hs[f, b, 2] = rC[k, f, b]
            _eval_one(Hs, nk[k], Gk[k], Hk[k], a[k], c[k], bsc[k],
                      lam, tau, log_r, chi2, msl, any_missing, buf, out, k, work, iwork,
                      full_diag, FRES)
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
    def _hist_seg(X, cols, g, h, idx, st, en, dst):
        """dst[F, B, 3] <- raw (G, H, count) histograms of rows idx[st:en],
        feature f = column cols[f] of X."""
        F = cols.shape[0]
        dst[:] = 0.0
        for i in range(st, en):
            r = idx[i]
            gi = np.float64(g[r]); hi = np.float64(h[r])
            for f in range(F):
                b = X[r, cols[f]]
                if b >= 0:
                    dst[f, b, 0] += gi
                    dst[f, b, 1] += hi
                    dst[f, b, 2] += 1.0

    @njit
    def _subtract_hist(P, S):
        """P <- P - S on [F * B, 3] (G, H, count); bins left empty are set to
        exactly 0 (no float residue). Branch-free so it vectorises."""
        for i in range(P.shape[0]):
            c = P[i, 2] - S[i, 2]
            keep = 1.0 if c >= 0.5 else 0.0
            P[i, 0] = (P[i, 0] - S[i, 0]) * keep
            P[i, 1] = (P[i, 1] - S[i, 1]) * keep
            P[i, 2] = c * keep

    @njit
    def _step_serial(X, cols, g, h, idx, build, st, en, Ps, sub, Pp, H0, H1, ev,
                     nn, GG, HH, aa, cc, bb, lam, tau, log_r, chi2, msl,
                     any_missing, full_diag, buf, work, iwork, FRES2, out):
        """One growth step on one thread: optionally build the histogram of
        rows idx[st:en] into Ps and subtract it from Pp (Pp <- Pp - Ps), then
        evaluate node 0 (histogram H0) and/or node 1 (H1) where ev[c]; node c's
        sums / normalisation are nn[c], GG[c], HH[c], aa[c], cc[c], bb[c].
        Results go to out[:, c] (see evaluate_nodes)."""
        F, B = Ps.shape[0], Ps.shape[1]
        thr = tau * log_r
        half_t = 0.5 * thr if thr > 0.0 else 0.0
        if build:
            _hist_seg(X, cols, g, h, idx, st, en, Ps)
        if sub:
            _subtract_hist(Pp.reshape(F * B, 3), Ps.reshape(F * B, 3))
        for c in range(2):
            if ev[c]:
                Hc = H0 if c == 0 else H1
                boff = 0
                for f in range(F):
                    _eval_feature(Hc[f], nn[c], GG[c], HH[c], aa[c], cc[c], bb[c], lam,
                                  tau, log_r, half_t, chi2, msl, any_missing, buf, boff,
                                  full_diag, work, iwork, FRES2[c, f])
                    boff += int(FRES2[c, f, 4])
                _eval_finish(FRES2[c], F, tau, log_r, half_t, full_diag, buf, out, c)

    @_numba.njit(cache=True, nogil=True, error_model="numpy", parallel=True)
    def _step_par(Xt, cols, g, h, idx, build, st, en, Ps, sub, Pp, H0, H1, ev,
                  nn, GG, HH, aa, cc, bb, lam, tau, log_r, chi2, msl,
                  any_missing, buf, WORK, IWORK, FRES2, out):
        """_step_serial (without full_diag) as ONE parallel region: each
        thread takes whole features (histogram, subtraction, both nodes'
        candidates); the per-feature results are combined in feature order,
        so the outcome equals _step_serial's. Xt: bins as [F, N]."""
        F = Ps.shape[0]
        thr = tau * log_r
        half_t = 0.5 * thr if thr > 0.0 else 0.0
        m = en - st if build else 0
        gs = np.empty(m); hs = np.empty(m); rows = idx[st:st + m]
        for i in range(m):
            gs[i] = np.float64(g[rows[i]]); hs[i] = np.float64(h[rows[i]])
        ev0 = ev[0]; ev1 = ev[1]
        for f in _numba.prange(F):
            t = _numba.get_thread_id()
            if build:
                D = Ps[f]
                D[:] = 0.0
                xf = Xt[cols[f]]
                for i in range(m):
                    b = xf[rows[i]]
                    if b >= 0:
                        D[b, 0] += gs[i]
                        D[b, 1] += hs[i]
                        D[b, 2] += 1.0
            if sub:
                _subtract_hist(Pp[f], Ps[f])
            if ev0:
                _eval_feature(H0[f], nn[0], GG[0], HH[0], aa[0], cc[0], bb[0], lam, tau,
                              log_r, half_t, chi2, msl, any_missing, buf, 0, False,
                              WORK[t], IWORK[t], FRES2[0, f])
            if ev1:
                _eval_feature(H1[f], nn[1], GG[1], HH[1], aa[1], cc[1], bb[1], lam, tau,
                              log_r, half_t, chi2, msl, any_missing, buf, 0, False,
                              WORK[t], IWORK[t], FRES2[1, f])
        if ev0:
            _eval_finish(FRES2[0], F, tau, log_r, half_t, False, buf, out, 0)
        if ev1:
            _eval_finish(FRES2[1], F, tau, log_r, half_t, False, buf, out, 1)

    @njit
    def grow_leafwise(X, g, h, rows, cols, max_leaves, max_depth, msl, lam, tau, log_r,
                      chi2, any_missing, mode, y_offset, pool, full_diag, Xt, par):
        """Best-first growth of one tree, entirely compiled.

        Same algorithm and arithmetic as ScreeningTree._grow(growth="leafwise")
        with the numba kernels (rows kept in sorted order per node, sequential
        sums, float32-rounded histograms, smaller-child histogram +
        subtraction), so the result is bit-identical to that path.

        X: all binned rows [N_all, F_all]; the tree is grown on rows ``rows``
        (sorted) and features ``cols`` (column ids of X); g, h: per row of X.
        pool: float64 [max_leaves + 1, len(cols), B, 3] scratch for histograms.
        par: split histogram building, subtraction and split search across
        threads by feature (Xt: X as [F, N]); same result as par=False.
        Not combined with full_diag (which then runs single-threaded).

        Returns (ni [M, 9] int64: depth, n, feat, bin, dd, left, right, parent,
        is_leaf; nf [M, 2]: leaf_value, gain; M; leaf_of [N_all] (-1 for
        rows not in ``rows``);
        diag [D, 7]: node, n_acc, rho_max, rho_mean, rho_median, split_found,
        evaluated; D).
        """
        N = rows.shape[0]
        F = cols.shape[0]
        B = pool.shape[2]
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
        work = np.empty((6, B))
        iwork = np.empty(B + 1, np.int64)
        FRES2 = np.empty((2, F, 7))
        par = par and not full_diag
        T = _numba.config.NUMBA_NUM_THREADS if par else 1
        WORK = np.empty((T, 6, B))
        IWORK = np.empty((T, B + 1), np.int64)
        idx = rows.copy()
        tmp = np.empty(N, np.int64)


        # root
        M = 1
        seg[0, 0] = 0; seg[0, 1] = N
        for i in range(N):
            gi = np.float64(g[idx[i]]); hi = np.float64(h[idx[i]])
            sums[0, 0] += 1.0; sums[0, 1] += gi; sums[0, 2] += hi
            sums[0, 3] += gi * gi / max(hi, 1e-12); sums[0, 4] += gi * gi
        nfree -= 1; slot[0] = free[nfree]
        # histogram work of the next step: build rows [bst, ben) into slot
        # hs; if do_sub, slot hp <- hp - hs
        do_build = True; bst = 0; ben = N; hs_ = slot[0]; do_sub = False; hp_ = slot[0]
        ev = np.zeros(2, np.bool_)
        nn = np.zeros(2); GGv = np.zeros(2); HHv = np.zeros(2)
        aa = np.ones(2); cc = np.zeros(2); bbv = np.ones(2)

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
            # --- which pending nodes get a split search
            for j in range(2):
                ev[j] = False
            for j in range(npend):
                nd = pending[j]
                if ni[nd, 0] < max_depth and ni[nd, 1] >= 2 * msl:
                    ev[j] = True
                    n, G, H, Q, GG = sums[nd, 0], sums[nd, 1], sums[nd, 2], sums[nd, 3], sums[nd, 4]
                    a, c, b = _norm(mode, n, G, H, Q, GG)
                    nn[j] = n; GGv[j] = G; HHv[j] = H; aa[j] = a; cc[j] = c; bbv[j] = b
            # --- histograms + split search of the pending nodes (one step)
            if do_build or ev[0] or ev[1]:
                s0 = slot[pending[0]] if slot[pending[0]] >= 0 else hs_
                s1 = slot[pending[1]] if (npend > 1 and slot[pending[1]] >= 0) else hs_
                if par:
                    _step_par(Xt, cols, g, h, idx, do_build, bst, ben, pool[hs_], do_sub, pool[hp_],
                              pool[s0], pool[s1], ev, nn, GGv, HHv, aa, cc, bbv, lam, tau,
                              log_r, chi2, msl, any_missing, buf, WORK, IWORK, FRES2, out)
                else:
                    _step_serial(X, cols, g, h, idx, do_build, bst, ben, pool[hs_], do_sub, pool[hp_],
                                 pool[s0], pool[s1], ev, nn, GGv, HHv, aa, cc, bbv, lam, tau,
                                 log_r, chi2, msl, any_missing, full_diag, buf, work, iwork,
                                 FRES2, out)
            # --- bookkeeping, in the order of the Python loop: leaves first
            for j in range(npend):
                nd = pending[j]
                if not ev[j]:
                    ni[nd, 8] = 1
                    diag[D, 0] = nd; diag[D, 3] = np.nan; diag[D, 4] = np.nan
                    dpos[nd] = D; D += 1
                    if slot[nd] >= 0:
                        free[nfree] = slot[nd]; nfree += 1; slot[nd] = -1
            for j in range(npend):
                if not ev[j]:
                    continue
                nd = pending[j]
                a = aa[j]; b = bbv[j]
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
            do_build = False; do_sub = False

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
            xc = cols[f]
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
                x = X[r, xc]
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
                # built / subtracted in the next step, with the split search
                do_build = True; bst = seg[sm, 0]; ben = seg[sm, 1]; hs_ = ss
                do_sub = True; hp_ = ps
                slot[sm] = ss; slot[lg] = ps
            else:
                free[nfree] = ps; nfree += 1
            pending[0] = L; pending[1] = R; npend = 2

        for j in range(nfront):            # accepted but never expanded
            nd = front_order[j]
            if in_front[nd]:
                ni[nd, 8] = 1
                diag[dpos[nd], 5] = 0.0
        leaf_of = np.full(X.shape[0], -1, np.int64)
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

    @njit
    def predict_rows(X, rows, feat, sbin, lch, rch, ddir, leaf, val, out):
        """out[r] <- binned prediction of row r of X for r in rows."""
        for i in range(rows.shape[0]):
            r = rows[i]
            nd = 0
            while not leaf[nd]:
                x = X[r, feat[nd]]
                go_right = ddir[nd] if x < 0 else x > sbin[nd]
                nd = rch[nd] if go_right else lch[nd]
            out[r] = val[nd]

    @njit
    def shrink_values(parent, gain, raw, k):
        """James-Stein shrinkage top-down: child = parent' + w (child - parent),
        w = max(0, 1 - k / x_parent). Ids are ordered parents-first."""
        out = raw.copy()
        for i in range(1, raw.shape[0]):
            p = parent[i]
            x = gain[p]
            w = max(0.0, 1.0 - k / x) if x > 0 else 0.0
            out[i] = out[p] + w * (raw[i] - raw[p])
        return out
