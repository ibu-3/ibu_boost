"""Config transfer: is the tuned gap to LightGBM a search problem or a model problem?

For every (dataset, seed) of the tuned tabular run, take LightGBM's selected
config, translate it to SBT leaf-wise (num_leaves -> max_leaves,
min_child_samples -> min_samples_leaf, reg_lambda -> lam, same learning rate
and row / column subsampling) and refit SBT with several screening thresholds c
and shrinkage strengths k.  With c=0, k=0 SBT leaf-wise is the same algorithm
as LightGBM up to binning, tie-breaking and subsampling RNG, so

  * SBT(c=0, k=0) ~= LightGBM  ->  the gap in the tuned run was the search;
  * the best of {c, k} on validation vs LightGBM  ->  does screening / shrinkage
    add anything on top of a good config.

Requires benchmarks/results_tabular_tuned.json.  Usage:
    python benchmarks/bench_transfer.py [--jobs 4]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_tabular import fit_predict, load, scores, split  # noqa: E402

# (c, shrinkage) variants refit on top of the transferred config
VARIANTS = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (0.0, 1.0), (0.0, 2.0)]


def translate(lgbm_cfg: dict) -> dict:
    c = lgbm_cfg
    out = {"learning_rate": c.get("learning_rate", 0.1),
           "max_leaves": c.get("num_leaves", 31),
           "min_samples_leaf": c.get("min_child_samples", 20),
           "lam": max(c.get("reg_lambda", 0.0), 1e-6)}
    if c.get("subsample", 1.0) < 1.0:
        out["subsample"] = c["subsample"]
    if c.get("colsample_bytree", 1.0) < 1.0:
        out["colsample_bytree"] = c["colsample_bytree"]
    return out


def run_one(row):
    name, X, y, task = load(row["did"])
    tr, va, te = split(len(y), row["seed"])
    base = translate({} if row["config"] == "default" else row["config"])
    res = []
    for c, k in VARIANTS:
        cfg = dict(base, c=c, shrinkage=k)
        t0 = time.perf_counter()
        vloss, p = fit_predict("sbt_ss", task, cfg, X[tr], y[tr], X[va], y[va], X[te], tuned=True)
        res.append({"c": c, "shrinkage": k, "val_loss": float(vloss),
                    "time_s": time.perf_counter() - t0, **scores(task, y[te], p)})
    return {"did": row["did"], "name": name, "task": task, "seed": row["seed"],
            "lgbm": {kk: row[kk] for kk in ("auc", "r2", "acc") if kk in row},
            "lgbm_config": row["config"], "base": base, "variants": res}


def summarize(rows):
    met = lambda t: "auc" if t == "clf" else "r2"
    by = {}
    for r in rows:
        by.setdefault((r["task"], r["name"]), []).append(r)
    names = [f"c={c:g},k={k:g}" for c, k in VARIANTS]
    lines = ["| dataset | metric | LightGBM | " + " | ".join(names) + " | SBT val-selected |",
             "|---|---|---|" + "---|" * (len(names) + 1)]
    diffs = {n: [] for n in names + ["sel"]}
    for (task, name) in sorted(by):
        rs = by[(task, name)]; m = met(task)
        lg = np.mean([r["lgbm"][m] for r in rs])
        v = [np.mean([r["variants"][i][m] for r in rs]) for i in range(len(VARIANTS))]
        sel = np.mean([min(r["variants"], key=lambda x: x["val_loss"])[m] for r in rs])
        for n, x in zip(names + ["sel"], v + [sel]):
            diffs[n].append(x - lg)
        best = max([lg] + v + [sel])
        fmt = lambda x: f"**{x:.4f}**" if x == best else f"{x:.4f}"
        lines.append(f"| {name} | {m} | {fmt(lg)} | " + " | ".join(fmt(x) for x in v) + f" | {fmt(sel)} |")
    lines += ["", "Difference to LightGBM (win / loss / tie within 1e-4, median, mean)", ""]
    for n, d in diffs.items():
        d = np.array(d)
        lines.append(f"- {n if n != 'sel' else 'SBT val-selected'}: {int((d > 1e-4).sum())} / "
                     f"{int((d < -1e-4).sum())} / {int((abs(d) <= 1e-4).sum())}, "
                     f"median {np.median(d):+.4f}, mean {np.mean(d):+.4f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--datasets", type=int, nargs="*", default=None)
    args = ap.parse_args()
    here = Path(__file__).parent
    src = [r for r in json.loads((here / "results_tabular_tuned.json").read_text())
           if r["model"] == "lgbm" and (args.datasets is None or r["did"] in args.datasets)]
    out = here / "results_transfer.json"
    done = json.loads(out.read_text()) if out.exists() else []
    have = {(r["did"], r["seed"]) for r in done}
    todo = [r for r in src if (r["did"], r["seed"]) not in have]
    print(f"{len(todo)} jobs ({len(done)} cached)", flush=True)
    from joblib import Parallel, delayed
    rows = list(done)
    par = Parallel(n_jobs=args.jobs, return_as="generator_unordered")
    for r in par(delayed(run_one)(x) for x in todo):
        rows.append(r)
        out.write_text(json.dumps(rows, indent=1))
        print(f"[{len(rows)}/{len(src)}] {r['name'][:30]:30s} seed={r['seed']}", flush=True)
    md = summarize(rows)
    print(md)
    (here / "results_transfer.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
