"""
Large-scale benchmark: accuracy and training time on 100k-2M rows.

Datasets
  higgs_98k       OpenML 23512 (HIGGS subset), binary, F=28
  covtype_581k    sklearn covertype, binary (class 2 vs rest), F=54
  friedman1_2M    synthetic regression, noise=1, F=10

Models (n_estimators=300, max_depth=6, lr=0.1, min_samples_leaf=20, λ=1)
  SBT non-oblivious / oblivious on GPU (Triton) — full run
  SBT on CPU — timed on 10 rounds only (predictions match GPU, see
               tests/test_triton_consistency.py); reported as s/round
  LightGBM (CPU, all cores), XGBoost hist (CPU, all cores), XGBoost (CUDA)

Single seed (80/20 split). Times exclude data loading; SBT times include
binning.

Run:
    python benchmarks/bench_large.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.datasets import fetch_covtype, fetch_openml, make_friedman1
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from ibu_boost import ScreeningBooster

N_EST, DEPTH, LR, MIN_LEAF, LAM = 300, 6, 0.1, 20, 1.0
CPU_ROUNDS = 10


def load():
    d = fetch_openml(data_id=23512, as_frame=False, parser="liac-arff")
    yield "higgs_98k", d.data.astype(np.float64), (d.target == "1").astype(np.float32), "binary"
    X, y = fetch_covtype(return_X_y=True)
    yield "covtype_581k", X.astype(np.float64), (y == 2).astype(np.float32), "binary"
    X, y = make_friedman1(2_000_000, noise=1.0, random_state=0)
    yield "friedman1_2M", X, y.astype(np.float32), "regression"


def score(task, y, p):
    if task == "binary":
        return {"auc": float(roc_auc_score(y, p))}
    return {"rmse": float(np.sqrt(np.mean((y - p) ** 2)))}


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t


def run_sbt(task, tree_type, device, n_est, Xtr, ytr):
    m = ScreeningBooster(n_estimators=n_est, learning_rate=LR, max_depth=DEPTH,
                         min_samples_leaf=MIN_LEAF, tree_type=tree_type,
                         objective=task, device=device)
    m.fit(Xtr, ytr)
    return m


def main():
    import torch
    # warm up Triton JIT so compile time is not billed to the first dataset
    rng = np.random.default_rng(0)
    Xw, yw = rng.normal(size=(5000, 5)), rng.integers(0, 2, 5000).astype(np.float32)
    for tt in ("non_oblivious", "oblivious"):
        for task in ("binary", "regression"):
            run_sbt(task, tt, "cuda", 2, Xw, yw)
    torch.cuda.synchronize()

    results = {}
    for name, X, y, task in load():
        print(f"\n=== {name}  N={len(X):,}  F={X.shape[1]} ===", flush=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
        res = {}

        for tt in ("non_oblivious", "oblivious"):
            m, t = timed(lambda: run_sbt(task, tt, "cuda", N_EST, Xtr, ytr))
            p = m.predict_proba(Xte) if task == "binary" else m.predict(Xte)
            res[f"SBT {tt} (GPU)"] = {**score(task, yte, p), "time_s": t}
            _, tc = timed(lambda: run_sbt(task, tt, "cpu", CPU_ROUNDS, Xtr, ytr))
            res[f"SBT {tt} (CPU)"] = {"time_s_est": tc / CPU_ROUNDS * N_EST,
                                      "s_per_round": tc / CPU_ROUNDS}
            print(f"  SBT {tt:<13} GPU {res[f'SBT {tt} (GPU)']}  CPU ~{tc / CPU_ROUNDS:.2f}s/round", flush=True)

        common = dict(n_estimators=N_EST, learning_rate=LR, max_depth=DEPTH, reg_lambda=LAM)
        if task == "binary":
            lm = lgb.LGBMClassifier(num_leaves=2 ** DEPTH - 1, min_child_samples=MIN_LEAF, verbose=-1, **common)
            m, t = timed(lambda: lm.fit(Xtr, ytr))
            res["LightGBM (CPU)"] = {**score(task, yte, lm.predict_proba(Xte)[:, 1]), "time_s": t}
            for dev in ("cpu", "cuda"):
                xm = xgb.XGBClassifier(tree_method="hist", device=dev, min_child_weight=1,
                                       verbosity=0, **common)
                m, t = timed(lambda: xm.fit(Xtr, ytr))
                res[f"XGBoost ({dev.upper()})"] = {**score(task, yte, xm.predict_proba(Xte)[:, 1]), "time_s": t}
        else:
            lm = lgb.LGBMRegressor(num_leaves=2 ** DEPTH - 1, min_child_samples=MIN_LEAF, verbose=-1, **common)
            m, t = timed(lambda: lm.fit(Xtr, ytr))
            res["LightGBM (CPU)"] = {**score(task, yte, lm.predict(Xte)), "time_s": t}
            for dev in ("cpu", "cuda"):
                xm = xgb.XGBRegressor(tree_method="hist", device=dev, min_child_weight=1,
                                      verbosity=0, **common)
                m, t = timed(lambda: xm.fit(Xtr, ytr))
                res[f"XGBoost ({dev.upper()})"] = {**score(task, yte, xm.predict(Xte)), "time_s": t}
        for k in ("LightGBM (CPU)", "XGBoost (CPU)", "XGBoost (CUDA)"):
            print(f"  {k:<22} {res[k]}", flush=True)
        results[name] = res

    out = Path(__file__).parent / "results_large.json"
    out.write_text(json.dumps({"config": {"n_estimators": N_EST, "max_depth": DEPTH, "lr": LR,
                                          "min_samples_leaf": MIN_LEAF, "cpu_rounds": CPU_ROUNDS},
                               "results": results}, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
