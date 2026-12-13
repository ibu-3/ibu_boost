"""Run one screening-statistic variant on the binary datasets of a split.
usage: run_variant.py NAME NORM SV LAM SPLIT   (env set by the caller)"""
import sys, json, time, warnings, os
import numpy as np
from pathlib import Path; _R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(_R / "benchmarks")); sys.path.insert(0, str(_R))
warnings.filterwarnings("ignore")
import bench_tabular as bt
from ibu_boost import ScreeningBooster, ScreeningParams
import ibu_boost.screening_split as ss
from ibu_boost import _numba_kernels as nk
from sklearn.metrics import roc_auc_score, log_loss
name, norm, sv, lam, split = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
c_thr = float(sys.argv[6]) if len(sys.argv) > 6 else 4.0
assert nk._SV == sv, (nk._SV, sv)
ss.GRAD_NORMALIZATION = norm
ids = [d for d in (bt.DEV if split == "dev" else bt.HOLDOUT) if d in bt.CLF]
out = []
for did in ids:
    dname, X, y, task = bt.load(did)
    for seed in range(3):
        tr, va, te = bt.split(len(X), seed)
        m = ScreeningBooster(objective="binary", n_jobs=1, random_state=seed,
                             params=ScreeningParams.from_threshold(c_thr, gain_mode="chi2", lam=lam))
        t = time.perf_counter(); m.fit(X[tr], y[tr]); dt = time.perf_counter() - t
        p = np.clip(m.predict_proba(X[te]).astype(np.float64), 1e-7, 1 - 1e-7)
        ns = np.mean([len(tt.split_stats()[0]) for tt in m.trees_])
        late = np.mean([len(tt.split_stats()[0]) for tt in m.trees_[-200:]])
        out.append(dict(variant=name, did=did, name=dname, seed=seed, auc=roc_auc_score(y[te], p),
                        logloss=log_loss(y[te], p), time_s=dt, splits_per_tree=ns, late_splits=late))
        print(name, dname, seed, f"auc={out[-1]['auc']:.4f} ll={out[-1]['logloss']:.4f} splits={ns:.1f} late={late:.1f} {dt:.1f}s", flush=True)
json.dump(out, open(Path(__file__).parent / f"res_{split}_{name}.json", "w"), indent=1)
