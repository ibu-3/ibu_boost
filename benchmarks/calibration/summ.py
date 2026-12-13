import json, sys, glob, numpy as np
from scipy.stats import wilcoxon
split = sys.argv[1]; base = sys.argv[2] if len(sys.argv) > 2 else "base"
R = {}
for f in glob.glob(f"res_{split}_*.json"):
    for r in json.load(open(f)): R.setdefault(r["variant"], []).append(r)
def per_ds(v, key):
    d = {}
    for r in R[v]: d.setdefault(r["name"], []).append(r[key])
    return {k: np.mean(x) for k, x in d.items()}
names = sorted(per_ds(base, "auc"))
print(f"{'variant':10s} {'AUC':>7s} {'logloss':>8s} {'dAUC vs '+base:>14s} {'W/L':>6s} {'p':>6s} {'dLL':>9s} {'splits':>7s} {'late':>6s} {'time':>6s}")
for v in sorted(R):
    a = per_ds(v, "auc"); l = per_ds(v, "logloss")
    ab = per_ds(base, "auc"); lb = per_ds(base, "logloss")
    d = np.array([a[n] - ab[n] for n in names]); dl = np.array([l[n] - lb[n] for n in names])
    p = wilcoxon(d).pvalue if d.any() else 1
    print(f"{v:10s} {np.mean(list(a.values())):7.4f} {np.mean(list(l.values())):8.4f} {d.mean():+14.5f} {(d>0).sum():>3d}/{(d<0).sum():<2d} {p:6.3f} {dl.mean():+9.5f} {np.mean(list(per_ds(v,'splits_per_tree').values())):7.1f} {np.mean(list(per_ds(v,'late_splits').values())):6.1f} {np.mean(list(per_ds(v,'time_s').values())):6.1f}")
if len(sys.argv) > 3:
    for n in names:
        print(f"  {n:32s} " + " ".join(f"{v}={per_ds(v,'auc')[n]:.4f}" for v in sorted(R)))
