"""
Does screening add anything over plain argmax-gain?

Screening reduces to one threshold t = tau * ln(r) on the *normalised* gain
(fraction of the node's standardised-gradient variance explained by a split).
This benchmark asks whether tuning t helps generalisation, and how that
compares with tuning LightGBM's absolute `min_gain_to_split`.

Protocol
--------
60/20/20 train/val/test, 5 seeds. Shared: n_estimators=200, lr=0.1,
max_depth=6, min_samples_leaf=20, lambda=1, 255 bins.

  SBT  t=0        screening off (plain argmax-gain)
  SBT  default    s_w=-2, s_r=-6  (t ~ 3.4e-4)
  SBT  tuned      t chosen on val from T_GRID (9 values incl. 0)
  SBT  chi2 tuned gain_mode="chi2": threshold c on the raw standardised gain
                  (n-aware), chosen on val from C_GRID (9 values incl. 0)
  SBT  auto       params="auto": c re-chosen every round on the same val set
                  by pruning (learned threshold; same data budget as tuned)
  LGBM mg=0       min_gain_to_split = 0
  LGBM tuned      min_gain_to_split chosen on val from 9 values incl. 0,
                  scaled by N_train * var(y) (regression) or N_train (binary)
                  so the grid is comparable across datasets.

Selection metric = test metric: RMSE (regression), log-loss (binary; AUC
also reported).

Run:
    python benchmarks/bench_screening_value.py            # full (~10 min, parallel)
    python benchmarks/bench_screening_value.py --quick    # 2 seeds, 3 datasets
    python benchmarks/bench_screening_value.py --full-check
        # apply the leave-one-out defaults to full California / Adult
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from joblib import Parallel, delayed
from sklearn.datasets import fetch_california_housing, make_classification, make_friedman1
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ibu_boost import ScreeningBooster, ScreeningParams  # noqa: E402

N_EST, LR, DEPTH, MIN_LEAF, LAM = 200, 0.1, 6, 20, 1.0
S_W = -2.0
T_GRID = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
MG_REL = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
C_GRID = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
DEFAULT_PARAMS = ScreeningParams(s_w=-2.0, s_r=-6.0, lam=LAM)


def params_for_threshold(t: float, gain_mode: str = "fraction") -> ScreeningParams:
    return ScreeningParams.from_threshold(t, gain_mode=gain_mode, lam=LAM)


def effective_threshold(p: ScreeningParams) -> float:
    return p.threshold()


# ---------------------------------------------------------------------------
# Datasets: name -> (X, y, task)
# ---------------------------------------------------------------------------


def _subsample(X, y, n, seed=12345):
    idx = np.random.default_rng(seed).permutation(len(X))[:n]
    return X[idx], y[idx]


def load_datasets(quick: bool):
    ds = {}
    for n in (500, 2000):
        for noise in (1.0, 5.0):
            X, y = make_friedman1(n, noise=noise, random_state=0)
            ds[f"friedman1_n{n}_noise{noise:g}"] = (X, y.astype(np.float32), "regression")
    X, y = fetch_california_housing(return_X_y=True)
    ds["california_n2000"] = (*_subsample(X, y.astype(np.float32), 2000), "regression")

    X, y = make_classification(2000, n_features=20, n_informative=6, flip_y=0.2,
                               class_sep=0.8, random_state=0)
    ds["synth_cls_flip0.2"] = (X, y.astype(np.float32), "binary")
    from bench_classification import load_adult, load_titanic
    X, y, _ = load_adult()
    ds["adult_n3000"] = (*_subsample(X, y, 3000), "binary")
    X, y, _ = load_titanic()
    ds["titanic"] = (X, y, "binary")

    if quick:
        keep = ["friedman1_n500_noise5", "california_n2000", "synth_cls_flip0.2"]
        ds = {k: ds[k] for k in keep}
    return ds


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _score(task, y, pred):
    if task == "regression":
        return {"loss": float(np.sqrt(np.mean((y - pred) ** 2)))}
    p = np.clip(pred, 1e-7, 1 - 1e-7)
    return {"loss": float(log_loss(y, p)), "auc": float(roc_auc_score(y, p))}


def fit_sbt(task, params, Xtr, ytr, eval_set=None):
    m = ScreeningBooster(n_estimators=N_EST, learning_rate=LR, max_depth=DEPTH,
                         min_samples_leaf=MIN_LEAF, params=params,
                         tree_type="non_oblivious", objective=task)
    m.fit(Xtr, ytr, eval_set=eval_set)
    predict = m.predict_proba if task == "binary" else m.predict
    leaves = float(np.mean([t.n_leaves for t in m.trees_]))
    return predict, leaves


def fit_lgbm(task, min_gain, Xtr, ytr):
    cls = lgb.LGBMClassifier if task == "binary" else lgb.LGBMRegressor
    m = cls(n_estimators=N_EST, learning_rate=LR, max_depth=DEPTH,
            num_leaves=2 ** DEPTH - 1, min_child_samples=MIN_LEAF, reg_lambda=LAM,
            min_split_gain=min_gain, verbose=-1, n_jobs=1)
    m.fit(Xtr, ytr)
    if task == "binary":
        return lambda X: m.predict_proba(X)[:, 1], float(np.mean(
            [t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]]))
    return m.predict, float(np.mean(
        [t["num_leaves"] for t in m.booster_.dump_model()["tree_info"]]))


def run_one(name, X, y, task, seed):
    strat = y if task == "binary" else None
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=seed, stratify=strat)
    strat2 = ytmp if task == "binary" else None
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=seed, stratify=strat2)

    out = {"dataset": name, "task": task, "seed": seed}

    # --- SBT: grid over t ---
    sbt = []
    for t in T_GRID:
        pred, leaves = fit_sbt(task, params_for_threshold(t), Xtr, ytr)
        sbt.append({"t": t, "val": _score(task, yva, pred(Xva)),
                    "test": _score(task, yte, pred(Xte)), "leaves": leaves})
    best = min(sbt, key=lambda r: r["val"]["loss"])
    out["sbt_off"] = sbt[0]
    out["sbt_tuned"] = best
    pred, leaves = fit_sbt(task, DEFAULT_PARAMS, Xtr, ytr)
    out["sbt_default"] = {"t": effective_threshold(DEFAULT_PARAMS),
                          "test": _score(task, yte, pred(Xte)), "leaves": leaves}
    out["sbt_grid"] = [{"t": r["t"], "val_loss": r["val"]["loss"],
                        "test_loss": r["test"]["loss"], "leaves": r["leaves"]} for r in sbt]

    # --- SBT chi2 mode: grid over c ---
    chi = []
    for c in C_GRID:
        pred, leaves = fit_sbt(task, params_for_threshold(c, "chi2"), Xtr, ytr)
        chi.append({"c": c, "val": _score(task, yva, pred(Xva)),
                    "test": _score(task, yte, pred(Xte)), "leaves": leaves})
    out["chi2_tuned"] = min(chi, key=lambda r: r["val"]["loss"])
    out["chi2_c2"] = chi[C_GRID.index(2.0)]

    # --- SBT auto: threshold learned per round on the same val set ---
    pred, leaves = fit_sbt(task, "auto", Xtr, ytr, eval_set=(Xva, yva))
    out["sbt_auto"] = {"test": _score(task, yte, pred(Xte)), "leaves": leaves}
    out["chi2_grid"] = [{"c": r["c"], "val_loss": r["val"]["loss"],
                         "test_loss": r["test"]["loss"], "leaves": r["leaves"]} for r in chi]

    # --- LightGBM: grid over min_gain_to_split ---
    base = len(ytr) * (float(np.var(ytr)) if task == "regression" else 1.0)
    lg = []
    for rel in MG_REL:
        pred, leaves = fit_lgbm(task, rel * base, Xtr, ytr)
        lg.append({"mg_rel": rel, "val": _score(task, yva, pred(Xva)),
                   "test": _score(task, yte, pred(Xte)), "leaves": leaves})
    out["lgbm_off"] = lg[0]
    out["lgbm_tuned"] = min(lg, key=lambda r: r["val"]["loss"])
    out["lgbm_grid"] = [{"mg_rel": r["mg_rel"], "val_loss": r["val"]["loss"],
                         "test_loss": r["test"]["loss"], "leaves": r["leaves"]} for r in lg]
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def summarise(rows):
    names = list(dict.fromkeys(r["dataset"] for r in rows))
    methods = ["sbt_off", "sbt_default", "sbt_tuned", "chi2_c2", "chi2_tuned", "sbt_auto",
               "lgbm_off", "lgbm_tuned"]
    lines = []
    hdr = ("| dataset | metric | SBT t=0 | SBT old default | SBT frac tuned | SBT chi2 c=2 | SBT chi2 tuned "
           "| SBT auto | LGBM mg=0 | LGBM tuned | Δ frac | Δ chi2 | Δ LGBM |")
    lines += [hdr, "|" + "---|" * 13]
    summary = {}
    for n in names:
        rs = [r for r in rows if r["dataset"] == n]
        metric = "RMSE" if rs[0]["task"] == "regression" else "logloss"
        m = {k: np.array([r[k]["test"]["loss"] for r in rs]) for k in methods}
        d_sbt = m["sbt_tuned"] - m["sbt_off"]
        d_lgb = m["lgbm_tuned"] - m["lgbm_off"]
        d_chi = m["chi2_tuned"] - m["sbt_off"]
        summary[n] = {k: [float(v.mean()), float(v.std())] for k, v in m.items()}
        summary[n]["delta_sbt"] = [float(d_sbt.mean()), float(d_sbt.std())]
        summary[n]["delta_lgbm"] = [float(d_lgb.mean()), float(d_lgb.std())]
        summary[n]["chosen_t"] = [r["sbt_tuned"]["t"] for r in rs]
        summary[n]["chosen_mg_rel"] = [r["lgbm_tuned"]["mg_rel"] for r in rs]
        summary[n]["chosen_c"] = [r["chi2_tuned"]["c"] for r in rs]
        summary[n]["delta_chi2"] = [float(d_chi.mean()), float(d_chi.std())]
        summary[n]["leaves"] = {k: float(np.mean([r[k]["leaves"] for r in rs])) for k in methods}
        if rs[0]["task"] == "binary":
            summary[n]["auc"] = {k: float(np.mean([r[k]["test"]["auc"] for r in rs])) for k in methods}
        cells = [f"{m[k].mean():.4f}" for k in methods]
        lines.append(f"| {n} | {metric} | " + " | ".join(cells)
                     + f" | {d_sbt.mean():+.4f} | {d_chi.mean():+.4f} | {d_lgb.mean():+.4f} |")
    lines += ["", lodo_transfer(rows, names)]
    return "\n".join(lines), summary


def lodo_transfer(rows, names):
    """Leave-one-dataset-out: can ONE threshold value serve as a default?

    For each held-out dataset D, pick the grid value minimising the mean
    relative val loss (loss / loss_at_off) over the *other* datasets, then
    report D's test loss at that value relative to D's off setting. Tests
    whether the relative SBT threshold transfers better than LightGBM's
    (N*var-scaled) absolute min_gain_to_split.
    """
    def rel_val(grid_key, r):
        g = r[grid_key]
        return np.array([x["val_loss"] / g[0]["val_loss"] for x in g])

    lines = ["Leave-one-dataset-out default (test loss relative to off; <1 = better)",
             "| held-out | frac t | frac rel | chi2 c | chi2 rel | LGBM mg_rel | LGBM rel |",
             "|---|---|---|---|---|---|---|"]
    for D in names:
        cells = []
        for grid_key, grid, label in (("sbt_grid", T_GRID, "t"), ("chi2_grid", C_GRID, "c"),
                                      ("lgbm_grid", MG_REL, "mg_rel")):
            others = [rel_val(grid_key, r) for r in rows if r["dataset"] != D]
            k = int(np.argmin(np.mean(others, axis=0)))
            rel_test = [r[grid_key][k]["test_loss"] / r[grid_key][0]["test_loss"]
                        for r in rows if r["dataset"] == D]
            cells += [f"{grid[k]:g}", f"{np.mean(rel_test):.4f}"]
        lines.append(f"| {D} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def full_check(jobs: int):
    """Apply candidate defaults to the *full* California / Adult datasets
    (3 seeds, 80/20, 100 trees — the main README benchmark setting)."""
    from bench_classification import load_adult
    Xc, yc = fetch_california_housing(return_X_y=True)
    Xa, ya, _ = load_adult()
    data = {"california": (Xc, yc.astype(np.float32), "regression"),
            "adult": (Xa, ya, "binary")}
    configs = [("old default", DEFAULT_PARAMS), ("auto (val 20%)", "auto")]
    configs += [(f"frac t={t:g}", params_for_threshold(t)) for t in (1e-3, 3e-3)]
    configs += [(f"chi2 c={c:g}", params_for_threshold(c, "chi2")) for c in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)]

    def one(dname, label, params, tree_type, seed):
        X, y, task = data[dname]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
        m = ScreeningBooster(n_estimators=100, max_depth=DEPTH, min_samples_leaf=MIN_LEAF,
                             params=params, tree_type=tree_type, objective=task).fit(Xtr, ytr)
        if task == "binary":
            return dname, label, tree_type, roc_auc_score(yte, m.predict_proba(Xte))
        return dname, label, tree_type, float(np.sqrt(np.mean((yte - m.predict(Xte)) ** 2)))

    tasks = [(d, lab, p, tt, s) for d in data for lab, p in configs
             for tt in ("non_oblivious", "oblivious") for s in (0, 1, 2)]
    res = Parallel(n_jobs=jobs, verbose=2)(delayed(one)(*t) for t in tasks)
    print("\n| config | California RMSE (non-obl / obl) | Adult AUC (non-obl / obl) |\n|---|---|---|")
    table = {}
    for lab, _ in configs:
        cells = []
        for d in data:
            v = [np.mean([r[3] for r in res if r[0] == d and r[1] == lab and r[2] == tt])
                 for tt in ("non_oblivious", "oblivious")]
            table.setdefault(lab, {})[d] = v
            cells.append(f"{v[0]:.4f} / {v[1]:.4f}")
        print(f"| {lab} | " + " | ".join(cells) + " |")
    out = Path(__file__).parent / "results_screening_full_check.json"
    out.write_text(json.dumps(table, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full-check", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.full_check:
        full_check(args.jobs)
        return
    seeds = [0, 1] if args.quick else [0, 1, 2, 3, 4]

    ds = load_datasets(args.quick)
    jobs = [(n, *ds[n], s) for n in ds for s in seeds]
    t0 = time.perf_counter()
    rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_one)(*j) for j in jobs)
    print(f"\nTotal {time.perf_counter() - t0:.0f}s")

    table, summary = summarise(rows)
    print(table)
    for n, s in summary.items():
        print(f"{n}: chosen t={s['chosen_t']}  c={s['chosen_c']}  mg_rel={s['chosen_mg_rel']}")

    out = Path(__file__).parent / "results_screening_value.json"
    out.write_text(json.dumps({"config": {"n_estimators": N_EST, "lr": LR, "max_depth": DEPTH,
                                          "min_samples_leaf": MIN_LEAF, "lam": LAM,
                                          "t_grid": T_GRID, "c_grid": C_GRID, "mg_rel_grid": MG_REL, "seeds": seeds},
                               "summary": summary, "rows": rows}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
