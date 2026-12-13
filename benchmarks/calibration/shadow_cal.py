"""Shadow gains by round for one variant (env set by caller): california + house_16H (clf)."""
import sys, warnings, numpy as np
from pathlib import Path; _R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(_R / "benchmarks")); sys.path.insert(0, str(_R))
warnings.filterwarnings("ignore")
import bench_tabular as bt
from ibu_boost import ScreeningBooster, ScreeningParams
import ibu_boost.screening_split as ss
name, norm, lam = sys.argv[1], sys.argv[2], float(sys.argv[3])
ss.GRAD_NORMALIZATION = norm
for did in bt.DEV:
    dname, X, y, task = bt.load(did)
    if dname not in ("california", "house_16H", "Higgs") or task != "clf": continue
    tr, _, _ = bt.split(len(X), 0); X, y = X[tr], y[tr]; F = X.shape[1]
    Xs = np.column_stack([X, X[np.random.default_rng(0).permutation(len(X))]])
    m = ScreeningBooster(objective="binary", n_jobs=1, params=ScreeningParams.from_threshold(4.0, gain_mode="chi2", lam=lam)).fit(Xs, y)
    line = []
    for a, b in [(0, 50), (50, 200), (200, 500), (500, 1000)]:
        fs = [m.trees_[i].split_stats() for i in range(a, b)]
        f = np.concatenate([x[0] for x in fs]); g = np.concatenate([x[1] for x in fs])
        sh = f >= F
        line.append(f"[{a}-{b}) sh={sh.mean():.2f} p99={np.percentile(g[sh],99) if sh.any() else 0:.0f} max={g[sh].max() if sh.any() else 0:.0f}")
    print(f"{name:7s} {dname:11s} " + "  ".join(line), flush=True)
