"""Categorical-feature benchmark (v0.11.0): Grinsztajn et al. (2022)
"categorical" suites, Grinsztajn protocol (train <= 10k, test <= 50k rows,
3 seeds), every library single-threaded with its own categorical handling:

  sbt        ScreeningBooster defaults, categorical_features="auto":
             codes for <= 32 levels, out-of-fold target statistics +
             frequency above (ibu_boost.categorical.CODES_MAX_LEVELS)
  sbt_ts     same, target statistics for every categorical column
  sbt_h128   same, codes up to 128 levels
  sbt_codes  ScreeningBooster defaults on pandas category codes (ordinal)
  sbt_pairs  sbt + categorical_pairs=True
  lgbm       LightGBM defaults, pandas category columns (native splits)
  xgb        XGBoost defaults, tree_method="hist", enable_categorical=True
  cat        CatBoost defaults, cat_features (ordered target statistics)

Usage: python benchmarks/bench_categorical.py [--jobs 4] [--data DIR]
DIR holds <id>.pkl files {name, X (DataFrame), y} (fetched with
fetch_openml(data_id=..., as_frame=True, parser="liac-arff")).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

CLF = [44156, 44157, 44159, 45035, 45036, 45038, 45039]
# extra binary datasets with high-cardinality categoricals (not Grinsztajn):
# Amazon_employee_access, adult, bank-marketing, credit-g, kick,
# kdd_internet_usage, telco-customer-churn
HIGHCARD = [4135, 1590, 1461, 31, 41162, 981, 42178]
REG = [44055, 44056, 44059, 44061, 44062, 44063, 44064, 44065, 44066, 44068,
       45041, 45042, 45043, 45045, 45046, 45047, 45048]
MODELS = ("sbt", "sbt_ts", "sbt_h128", "sbt_codes", "sbt_pairs", "lgbm", "xgb", "cat")
CODE_LEVELS = {"sbt": 32, "sbt_ts": 0, "sbt_h128": 128, "sbt_codes": 32, "sbt_pairs": 32}


def get(data_dir, did):
    d = pickle.load(open(Path(data_dir) / f"{did}.pkl", "rb"))
    X = d["X"].copy()
    cats = [c for c in X.columns if str(X[c].dtype) in ("category", "object", "str", "string")]
    for c in cats:
        X[c] = X[c].astype("category")
    task = "clf" if did in CLF + HIGHCARD else "reg"
    y = d["y"]
    if task == "clf":
        y = np.unique(np.asarray(y).astype(str), return_inverse=True)[1].astype(np.float32)
    else:
        y = np.asarray(y, dtype=np.float64).astype(np.float32)
    return d["name"], X, y, task, cats


def split(n, seed):
    p = np.random.default_rng(seed).permutation(n)
    n_tr = min(10_000, int(0.6 * n)); n_va = min(5_000, int(0.2 * n))
    n_te = min(50_000, n - n_tr - n_va)
    return p[:n_tr], p[n_tr + n_va:n_tr + n_va + n_te]


def run_one(args):
    data_dir, did, seed, models = args
    warnings.filterwarnings("ignore")
    name, X, y, task, cats = get(data_dir, did)
    tr, te = split(len(X), seed)
    Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
    clf = task == "clf"
    out = []
    for model in models:
        try:
            out.append(_fit_score(model, Xtr, Xte, ytr, yte, clf, cats, seed, did, name, task, X))
        except Exception as e:      # record and go on (e.g. a library failing to import)
            print(f"{name:34s} s{seed} {model:9s} ERROR {e!r}", flush=True)
    return out


def _fit_score(model, Xtr, Xte, ytr, yte, clf, cats, seed, did, name, task, X):
    if True:
        t = time.perf_counter()
        if model.startswith("sbt"):
            from ibu_boost import ScreeningBooster
            import ibu_boost.categorical as _cat
            _cat.CODES_MAX_LEVELS = CODE_LEVELS[model]
            m = ScreeningBooster(objective="binary" if clf else "regression", n_jobs=1, random_state=seed,
                                 categorical_pairs=model == "sbt_pairs")
            if model == "sbt_codes":
                def codes(D):
                    D = D.copy()
                    for c in cats:
                        D[c] = D[c].cat.codes.replace(-1, np.nan).astype(float)
                    return D
                A, B = codes(Xtr), codes(Xte)
            else:
                A, B = Xtr, Xte
            m.fit(A, ytr)
            p = m.predict_proba(B) if clf else m.predict(B)
        elif model == "lgbm":
            import lightgbm as lgb
            m = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(verbose=-1, n_jobs=1, random_state=seed)
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1] if clf else m.predict(Xte)
        elif model == "xgb":
            import xgboost as xgb
            m = (xgb.XGBClassifier if clf else xgb.XGBRegressor)(
                tree_method="hist", enable_categorical=True, n_jobs=1, random_state=seed)
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1] if clf else m.predict(Xte)
        else:
            import catboost as cb
            def prep(D):
                D = D.copy()
                for c in cats:      # CatBoost needs strings; NaN -> its own level
                    D[c] = D[c].astype(object).where(D[c].notna(), "__nan__").astype(str)
                return D
            m = (cb.CatBoostClassifier if clf else cb.CatBoostRegressor)(
                verbose=0, thread_count=1, random_seed=seed, allow_writing_files=False)
            m.fit(prep(Xtr), ytr, cat_features=cats)
            p = m.predict_proba(prep(Xte))[:, 1] if clf else m.predict(prep(Xte))
        dt = time.perf_counter() - t
        if clf:
            from sklearn.metrics import roc_auc_score
            score = roc_auc_score(yte, p)
        else:
            score = 1 - np.mean((yte - p) ** 2) / np.var(yte)
        print(f"{name:34s} s{seed} {model:9s} {'auc' if clf else 'r2'}={score:.4f} {dt:6.1f}s", flush=True)
        return dict(did=did, name=name, seed=seed, model=model, task=task, score=float(score),
                    time_s=dt, n_cat=len(cats), n_features=X.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", default=str(Path(__file__).with_name("results_categorical.json")))
    ap.add_argument("--ids", nargs="*", type=int, default=None)
    a = ap.parse_args()
    ids = [d for d in (a.ids or CLF + REG + HIGHCARD) if (Path(a.data) / f"{d}.pkl").exists()]
    rows = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else []   # resume
    done = {(r["did"], r["seed"], r["model"]) for r in rows}
    tasks = []
    for d in ids:
        for s_ in range(3):
            todo = [m for m in a.models if (d, s_, m) not in done]
            if todo:
                tasks.append((a.data, d, s_, todo))
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_one, tasks):
            rows += r
            Path(a.out).write_text(json.dumps(rows, indent=1))
    print("done", len(rows))


if __name__ == "__main__":
    main()
