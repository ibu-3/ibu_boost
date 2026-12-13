"""Wall-clock fit time with each library's out-of-the-box threading (no
thread arguments), one fit at a time, on the 17 HOLDOUT datasets (seed 0).
Complements bench_tabular.py, where every library runs single-threaded.

Usage: python benchmarks/bench_threads.py [--out results_threads.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_tabular as bt  # noqa: E402


def fit_time(model, task, Xtr, ytr):
    clf = task == "clf"
    if model == "sbt":
        from ibu_boost import ScreeningBooster
        m = ScreeningBooster(objective="binary" if clf else "regression")
    elif model == "lgbm":
        import lightgbm as lgb
        m = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(verbose=-1)
    elif model == "xgb":
        import xgboost as xgb
        m = (xgb.XGBClassifier if clf else xgb.XGBRegressor)(tree_method="hist")
    else:
        import catboost as cb
        m = (cb.CatBoostClassifier if clf else cb.CatBoostRegressor)(verbose=0, allow_writing_files=False)
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(Xtr, ytr)
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("results_threads.json")))
    ap.add_argument("--models", nargs="*", default=["sbt", "cat", "lgbm", "xgb"])
    args = ap.parse_args()
    rows = []
    # warm-up (numba cache load, library init)
    name, X, y, task = bt.load(bt.HOLDOUT[0]); tr, _, _ = bt.split(len(X), 0)
    for mdl in args.models:
        fit_time(mdl, task, X[tr][:300], y[tr][:300])
    for did in bt.HOLDOUT:
        name, X, y, task = bt.load(did)
        tr, _, _ = bt.split(len(X), 0)
        for mdl in args.models:
            s = fit_time(mdl, task, X[tr], y[tr])
            rows.append(dict(did=did, name=name, model=mdl, n_train=len(tr), n_features=X.shape[1], time_s=s))
            print(f"{name:28s} {mdl:5s} {s:7.2f}s", flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    print()
    for mdl in args.models:
        t = [r["time_s"] for r in rows if r["model"] == mdl]
        print(f"{mdl:5s} median {np.median(t):6.2f}s  total {sum(t):7.1f}s")


if __name__ == "__main__":
    main()
