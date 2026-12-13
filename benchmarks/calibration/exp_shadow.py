"""Shadow-feature experiment: append a permuted copy of every feature, fit,
and measure the share of importance each definition gives to shadows."""
import sys, warnings, numpy as np
from math import log
from scipy.stats import norm, chi2 as chi2d
from pathlib import Path; _R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(_R / "benchmarks")); sys.path.insert(0, str(_R))
import bench_tabular as bt
from ibu_boost import ScreeningBooster
import lightgbm as lgb
warnings.filterwarnings("ignore")

def ms_p(c, n, msl, m=254):
    """P(max over cut points of chi2_1 > c): Miller-Siegmund, capped by Bonferroni over m cuts."""
    b = np.sqrt(np.maximum(c, 1e-12))
    e1 = np.clip(msl / n, 1e-6, 0.49); e2 = 1 - e1
    p_ms = 4 * norm.pdf(b) / b + norm.pdf(b) * (b - 1 / b) * np.log(e2 * (1 - e1) / (e1 * (1 - e2)))
    return np.clip(np.minimum(p_ms, m * chi2d.sf(c, 1)), 0, 1)

def sbt_splits(m):
    rows = []
    for t in m.trees_:
        P = t._packed; ni = P["ni"]; inner = ni[:, 8] == 0
        rows.append(np.column_stack([P["feat"][inner], P["gain"][inner], ni[inner, 1]]))
    return np.vstack(rows)

def shares(imp, F):
    tot = imp.sum(); return imp[F:].sum() / tot if tot > 0 else np.nan


res = []
for did in bt.DEV:
    name, X, y, task = bt.load(did)
    tr, _, _ = bt.split(len(X), 0)
    X, y = X[tr], y[tr]
    F = X.shape[1]
    rng = np.random.default_rng(0)
    Xs = np.column_stack([X, X[rng.permutation(len(X))]])   # shadows: rows permuted jointly
    clf = task == "clf"
    m = ScreeningBooster(objective="binary" if clf else "regression", n_jobs=4).fit(Xs, y)
    S = sbt_splits(m); f = S[:, 0].astype(int); g = S[:, 1]; n = S[:, 2]
    p = np.minimum(1.0, (2 * F) * ms_p(g, n, 20))          # Bonferroni over 2F features
    ev = -np.log10(np.maximum(p, 1e-300))
    out = dict(
        gain=np.bincount(f, g, 2 * F), split=np.bincount(f, None, 2 * F).astype(float),
        excess=np.bincount(f, np.maximum(g - 4, 0), 2 * F),
        sig05=np.bincount(f, g * (p < 0.05), 2 * F), sig001=np.bincount(f, g * (p < 0.001), 2 * F),
        evid=np.bincount(f, ev, 2 * F),
    )
    L = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(verbose=-1, n_jobs=4).fit(Xs, y)
    out["lgbm_gain"] = L.booster_.feature_importance("gain").astype(float)
    out["lgbm_split"] = L.booster_.feature_importance("split").astype(float)
    r = {k: shares(v, F) for k, v in out.items()}
    r["frac_sig05_splits"] = float((p < 0.05).mean())
    res.append((name, F, r))
    print(f"{name:26s} F={F:3d} " + " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
keys = res[0][2].keys()
print("MEAN", " ".join(f"{k}={np.nanmean([r[k] for _,_,r in res]):.3f}" for k in keys))
