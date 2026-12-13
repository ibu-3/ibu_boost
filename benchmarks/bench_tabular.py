"""Broad accuracy benchmark: SBT vs LightGBM vs XGBoost on the numerical
suites of Grinsztajn et al. (2022), "Why do tree-based models still
outperform deep learning on tabular data?" (OpenML studies 336 / 337).

Protocol (per dataset, per seed):
  rows shuffled; train = min(10 000, 60 %), val = min(5 000, 20 %),
  test = min(50 000, rest). Features as given (all numerical).
  default : each library's out-of-the-box estimator, no validation data.
  tuned   : the same random-search budget for every model (--n-iter
            configs, the first one = the defaults), each fitted with up to
            1000 rounds and early stopping (50) on val; the config with the
            best val loss is evaluated on test.
Metrics: classification -> accuracy and AUC (all suites are binary);
regression -> R².

Usage:
  python benchmarks/bench_tabular.py --mode default --jobs 4
  python benchmarks/bench_tabular.py --mode tuned --n-iter 20 --jobs 4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CLF = [44089, 44120, 44121, 44122, 44123, 44125, 44126, 44128, 44129, 44130,
       45022, 45021, 45020, 45019, 45028, 45026]
REG = [44132, 44133, 44134, 44136, 44137, 44138, 44139, 44140, 44141, 44142,
       44143, 44144, 44145, 44146, 44147, 44148, 45032, 45033, 45034]
# Fixed before any default-tuning experiment (2026-12-13): defaults may be developed on
# DEV only; claims about defaults are made on HOLDOUT.
DEV = CLF[0::2] + REG[0::2]
HOLDOUT = CLF[1::2] + REG[1::2]
MODELS = ("sbt", "lgbm", "xgb", "sbt_lw", "sbt_ss", "sbt_ssb", "lgbm_b", "xgb_b", "cat", "sbt_auto")
# sbt_auto: the tuning-free SBT preset, chosen on DEV only (13 candidates, 2026-12-13)
SBT_AUTO = dict(n_estimators=1000, learning_rate=0.03, max_leaves=63, min_samples_leaf=20, lam=1.0,
                c=4.0, shrinkage=4.0, subsample=0.8, colsample_bytree=0.8)
# sbt_lw: growth="leafwise" (+ shrinkage in the search); sbt_ss: sbt_lw + row/column subsampling
# *_b: the same search plus the number of bins (num_bins / max_bin in {255, 1023})
MAX_ROUNDS, PATIENCE = 1000, 50


CACHE = Path.home() / "scikit_learn_data" / "ibu_tabular"


def load(did: int):
    """(name, X float64, y float32, task); parsed once, then cached as .npz
    (ARFF parsing of the large files takes minutes)."""
    f = CACHE / f"{did}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        return str(z["name"]), z["X"], z["y"], str(z["task"])
    name, X, y, task = _load_openml(did)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, name=name, X=X, y=y, task=task)
    return name, X, y, task


def _load_openml(did: int):
    from sklearn.datasets import fetch_openml
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            d = fetch_openml(data_id=did, as_frame=True, parser="auto")
        except Exception:   # sklearn pandas parser vs pandas 3 on some files
            d = fetch_openml(data_id=did, as_frame=True, parser="liac-arff")
    X = d.data.apply(lambda c: c.cat.codes if str(c.dtype) == "category" else c)
    X = X.to_numpy(dtype=np.float64)
    task = "clf" if did in CLF else "reg"
    if task == "clf":
        y = np.unique(np.asarray(d.target), return_inverse=True)[1].astype(np.float32)
    else:
        y = np.asarray(d.target, dtype=np.float64).astype(np.float32)
    return d.details.get("name", str(did)), X, y, task


def split(n: int, seed: int):
    p = np.random.default_rng(seed).permutation(n)
    n_tr = min(10_000, int(0.6 * n)); n_va = min(5_000, int(0.2 * n))
    n_te = min(50_000, n - n_tr - n_va)
    return p[:n_tr], p[n_tr:n_tr + n_va], p[n_tr + n_va:n_tr + n_va + n_te]


# --------------------------------------------------------------------------
# Search spaces (first config of every space = library defaults)
# --------------------------------------------------------------------------

def sample_config(model: str, rng: np.random.Generator, first: bool) -> dict:
    lu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    if model == "sbt":
        if first:
            return {"learning_rate": 0.1, "max_depth": 6, "min_samples_leaf": 20, "c": 2.0, "lam": 1.0}
        return {"learning_rate": lu(0.01, 0.3), "max_depth": int(rng.integers(2, 11)),
                "min_samples_leaf": int(rng.choice([1, 2, 5, 10, 20, 50, 100])),
                "c": float(rng.choice([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])),
                "lam": lu(1e-2, 10.0)}
    if model in ("sbt_ssb", "lgbm_b", "xgb_b"):
        cfg = sample_config(model[:-1] if model == "sbt_ssb" else model[:-2], rng, first)
        if not first:
            cfg["num_bins" if model == "sbt_ssb" else "max_bin"] = int(rng.choice([255, 1023]))
        return cfg
    if model == "sbt_ss":
        cfg = sample_config("sbt_lw", rng, first)
        if not first:
            cfg.update(subsample=float(rng.uniform(0.5, 1.0)),
                       colsample_bytree=float(rng.uniform(0.5, 1.0)))
        return cfg
    if model == "sbt_lw":
        if first:
            return {"learning_rate": 0.1, "max_leaves": 31, "min_samples_leaf": 20, "c": 2.0, "lam": 1.0}
        return {"learning_rate": lu(0.01, 0.3), "max_leaves": int(round(lu(4, 256))),
                "min_samples_leaf": int(rng.choice([1, 2, 5, 10, 20, 50, 100])),
                "c": float(rng.choice([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])),
                "lam": lu(1e-2, 10.0),
                "shrinkage": float(rng.choice([0.0, 0.0, 0.5, 1.0, 2.0, 4.0]))}
    if model == "sbt_auto":
        if first:
            return dict(SBT_AUTO)
        raise ValueError("sbt_auto is a fixed preset; use --mode default")
    if model == "cat":
        if first:
            return {}
        return {"learning_rate": lu(0.01, 0.3), "depth": int(rng.integers(2, 11)),
                "l2_leaf_reg": lu(1.0, 10.0), "random_strength": lu(0.1, 10.0),
                "bagging_temperature": float(rng.uniform(0.0, 1.0))}
    if model == "lgbm":
        if first:
            return {}
        return {"learning_rate": lu(0.01, 0.3), "num_leaves": int(round(lu(4, 256))),
                "min_child_samples": int(rng.choice([1, 2, 5, 10, 20, 50, 100])),
                "reg_lambda": lu(1e-3, 10.0),
                "min_split_gain": float(rng.choice([0.0, lu(1e-3, 1.0)])),
                "subsample": float(rng.uniform(0.5, 1.0)), "subsample_freq": 1,
                "colsample_bytree": float(rng.uniform(0.5, 1.0))}
    if model == "xgb":
        if first:
            return {}
        return {"learning_rate": lu(0.01, 0.3), "max_depth": int(rng.integers(2, 11)),
                "min_child_weight": lu(0.5, 50.0), "reg_lambda": lu(1e-3, 10.0),
                "gamma": float(rng.choice([0.0, lu(1e-3, 1.0)])),
                "subsample": float(rng.uniform(0.5, 1.0)),
                "colsample_bytree": float(rng.uniform(0.5, 1.0))}
    raise ValueError(model)


def fit_predict(model, task, cfg, Xtr, ytr, Xva=None, yva=None, Xte=None, tuned=False):
    """Fit; return (val_loss or nan, test predictions [prob for clf])."""
    clf = task == "clf"
    model = {"sbt_ssb": "sbt_ss", "sbt_auto": "sbt_ss", "lgbm_b": "lgbm", "xgb_b": "xgb"}.get(model, model)
    if model in ("sbt", "sbt_lw", "sbt_ss"):
        from ibu_boost import ScreeningBooster
        from ibu_boost.screening_split import ScreeningParams
        cfg = dict(cfg); c = cfg.pop("c", 2.0); lam = cfg.pop("lam", 1.0)
        if model in ("sbt_lw", "sbt_ss"):
            cfg.update(growth="leafwise", max_depth=64)
        # n_jobs=1: every library runs single-threaded here (fair timings)
        kw = dict(params=ScreeningParams.from_threshold(c, gain_mode="chi2", lam=lam),
                  objective="binary" if clf else "regression", n_jobs=1, **cfg)
        if tuned:
            m = ScreeningBooster(n_estimators=MAX_ROUNDS, early_stopping_rounds=PATIENCE, **kw)
            m.fit(Xtr, ytr, eval_set=(Xva, yva))
            vloss = m.eval_loss_[m.best_iteration_]
        else:
            m = ScreeningBooster(**kw).fit(Xtr, ytr); vloss = np.nan
        p = m.predict_proba(Xte) if clf else m.predict(Xte)
        return vloss, p
    if model == "lgbm":
        import lightgbm as lgb
        Est = lgb.LGBMClassifier if clf else lgb.LGBMRegressor
        if tuned:
            m = Est(n_estimators=MAX_ROUNDS, n_jobs=1, verbose=-1, **cfg)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
            vloss = float(list(m.best_score_["valid_0"].values())[0])
        else:
            m = Est(n_jobs=1, verbose=-1, **cfg).fit(Xtr, ytr); vloss = np.nan
        p = m.predict_proba(Xte)[:, 1] if clf else m.predict(Xte)
        return vloss, p
    if model == "cat":
        import catboost as cb
        Est = cb.CatBoostClassifier if clf else cb.CatBoostRegressor
        common = dict(thread_count=1, verbose=0, allow_writing_files=False, **cfg)
        if tuned:
            m = Est(iterations=MAX_ROUNDS, early_stopping_rounds=PATIENCE, **common)
            m.fit(Xtr, ytr, eval_set=(Xva, yva))
            vloss = float(list(m.get_best_score()["validation"].values())[0])
        else:
            m = Est(**common).fit(Xtr, ytr); vloss = np.nan
        p = m.predict_proba(Xte)[:, 1] if clf else m.predict(Xte)
        return vloss, p
    if model == "xgb":
        import xgboost as xgb
        Est = xgb.XGBClassifier if clf else xgb.XGBRegressor
        if tuned:
            m = Est(n_estimators=MAX_ROUNDS, n_jobs=1, early_stopping_rounds=PATIENCE,
                    tree_method="hist", **cfg)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            vloss = float(m.best_score)
        else:
            m = Est(n_jobs=1, tree_method="hist", **cfg).fit(Xtr, ytr); vloss = np.nan
        p = m.predict_proba(Xte)[:, 1] if clf else m.predict(Xte)
        return vloss, p
    raise ValueError(model)


def scores(task, y, p):
    if task == "clf":
        from sklearn.metrics import roc_auc_score
        return {"acc": float(np.mean((p > 0.5) == (y > 0.5))), "auc": float(roc_auc_score(y, p))}
    return {"r2": float(1 - np.mean((y - p) ** 2) / np.var(y))}


def run_one(did, seed, model, mode, n_iter):
    name, X, y, task = load(did)
    tr, va, te = split(len(y), seed)
    t0 = time.perf_counter()
    if mode == "default":
        _, p = fit_predict(model, task, sample_config(model, None, True), X[tr], y[tr], Xte=X[te])
        best_cfg = "default"
    else:
        rng = np.random.default_rng(1000 * seed + MODELS.index(model))
        best = (np.inf, None, None)
        for i in range(n_iter):
            cfg = sample_config(model, rng, first=(i == 0))
            vloss, p = fit_predict(model, task, cfg, X[tr], y[tr], X[va], y[va], X[te], tuned=True)
            if vloss < best[0]:
                best = (vloss, cfg, p)
        _, best_cfg, p = best
    return {"did": did, "name": name, "task": task, "seed": seed, "model": model,
            "n_train": len(tr), "n_features": X.shape[1], "time_s": time.perf_counter() - t0,
            "config": best_cfg, **scores(task, y[te], p)}


LABELS = {"sbt": "SBT", "lgbm": "LightGBM", "xgb": "XGBoost", "sbt_lw": "SBT leaf-wise",
          "sbt_ss": "SBT leaf-wise + subsampling", "sbt_ssb": "SBT ss + bins",
          "lgbm_b": "LightGBM + bins", "xgb_b": "XGBoost + bins", "cat": "CatBoost", "sbt_auto": "SBT auto preset"}


def summarize(rows, mode):
    import collections
    # with library defaults sbt_ss is the same model as sbt_lw (no subsampling), so drop it
    present = {r["model"] for r in rows}
    models = [m for m in MODELS if m in present and not (mode == "default" and m == "sbt_ss")]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    meta = {}
    for r in rows:
        by[r["did"]][r["model"]].append(r)
        meta[r["did"]] = (r["name"], r["task"], r["n_train"], r["n_features"])
    lines = [f"## mode = {mode}", "",
             "| dataset | task | n_train | F | metric | " + " | ".join(LABELS[m] for m in models) + " |",
             "|---|---|---|---|---|" + "---|" * len(models)]
    wins = collections.Counter(); ranks = collections.defaultdict(list); prim = []
    for did in sorted(by, key=lambda d: (meta[d][1], meta[d][0])):
        name, task, ntr, F = meta[did]
        for met in (["acc", "auc"] if task == "clf" else ["r2"]):
            vals = {m: np.mean([r[met] for r in by[did][m]]) for m in models if by[did][m]}
            if len(vals) < len(models):
                continue
            best = max(vals.values())
            cells = [f"**{vals[m]:.4f}**" if vals[m] == best else f"{vals[m]:.4f}" for m in models]
            lines.append(f"| {name} | {task} | {ntr} | {F} | {met} | " + " | ".join(cells) + " |")
            if met == ("auc" if task == "clf" else "r2"):
                prim.append(vals)
                for m in models:   # average rank for ties
                    better = sum(vals[o] > vals[m] for o in models)
                    tied = sum(vals[o] == vals[m] for o in models)
                    ranks[m].append(better + (tied + 1) / 2)
                for m in models:
                    if vals[m] == best:
                        wins[m] += 1   # ties count as a win for each tied model
    lines += ["", "Primary metric (AUC / R2): mean rank (ties averaged) and datasets won (ties shared)", ""]
    for m in models:
        if ranks[m]:
            lines.append(f"- {m}: mean rank {np.mean(ranks[m]):.2f}, wins {wins[m]} / {len(ranks[m])}")
    for ref in [m for m in ("lgbm", "lgbm_b") if m in models]:
        lines += ["", f"Head-to-head vs {ref} (win / loss / tie within 1e-4, median difference)", ""]
        for m in models:
            if m == ref:
                continue
            d = np.array([v[m] - v[ref] for v in prim])
            lines.append(f"- {m}: {int((d > 1e-4).sum())} / {int((d < -1e-4).sum())} / "
                         f"{int((abs(d) <= 1e-4).sum())}, median {np.median(d):+.4f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["default", "tuned"], default="default")
    ap.add_argument("--n-iter", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--datasets", type=int, nargs="*", default=None)
    ap.add_argument("--split", choices=["all", "dev", "holdout"], default="all")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dids = args.datasets or {"all": CLF + REG, "dev": DEV, "holdout": HOLDOUT}[args.split]

    ok = []
    for did in dids:   # download / cache serially first
        try:
            name, X, y, task = load(did)
        except Exception as e:   # e.g. OpenML checksum mismatch
            print(f"{did:6d} SKIPPED: {type(e).__name__}: {str(e)[:100]}", flush=True)
            continue
        ok.append(did)
        print(f"{did:6d} {name:40s} {task} n={len(y):7d} F={X.shape[1]}", flush=True)
    dids = ok

    out = Path(args.out or Path(__file__).with_name(f"results_tabular_{args.mode}.json"))
    done = json.loads(out.read_text()) if out.exists() else []
    have = {(r["did"], r["seed"], r["model"]) for r in done}
    jobs = [(d, s, m) for d in dids for s in range(args.seeds) for m in args.models
            if (d, s, m) not in have]
    # longest first: tuned SBT jobs dominate
    jobs.sort(key=lambda j: (not j[2].startswith("sbt"),))
    print(f"{len(jobs)} jobs to run ({len(done)} cached)", flush=True)

    from joblib import Parallel, delayed
    rows = list(done)
    par = Parallel(n_jobs=args.jobs, return_as="generator_unordered", verbose=0)
    for r in par(delayed(run_one)(d, s, m, args.mode, args.n_iter) for d, s, m in jobs):
        rows.append(r)
        out.write_text(json.dumps(rows, indent=1))
        met = "auc" if r["task"] == "clf" else "r2"
        print(f"[{len(rows)}/{len(done) + len(jobs)}] {r['name'][:30]:30s} "
              f"seed={r['seed']} {r['model']:4s} {met}={r[met]:.4f} ({r['time_s']:.0f}s)", flush=True)

    md = summarize(rows, args.mode)
    print(md)
    Path(str(out).replace(".json", ".md")).write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
