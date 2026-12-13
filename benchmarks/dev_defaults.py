"""Evaluate candidate SBT default configs on the DEV split only (no validation data used)."""
from pathlib import Path
import sys,json,warnings,time,collections
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_tabular import load, split, fit_predict, scores, DEV
from joblib import Parallel, delayed
from pathlib import Path
from scipy.stats import wilcoxon
base=dict(n_estimators=1000, learning_rate=0.05, max_leaves=31, min_samples_leaf=20, lam=1.0)
CANDS={
 "A_lr05_c2":      dict(base, c=2.0),
 "B_+k2":          dict(base, c=2.0, shrinkage=2.0),
 "C_+ss":          dict(base, c=2.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8),
 "D_C_c0":         dict(base, c=0.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8),
 "E_C_c4":         dict(base, c=4.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8),
 "F_C_lr03":       dict(base, c=2.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8, learning_rate=0.03),
 "G_c4_lr03":      dict(base, c=4.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8, learning_rate=0.03),
 "H_c8":           dict(base, c=8.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8),
 "I_c8_lr03":      dict(base, c=8.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8, learning_rate=0.03),
 "J_G_k4":         dict(base, c=4.0, shrinkage=4.0, subsample=0.8, colsample_bytree=0.8, learning_rate=0.03),
 "K_G_l63":        dict(base, c=4.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8, learning_rate=0.03, max_leaves=63),
 "L_c4_lr02_2k":   dict(base, c=4.0, shrinkage=2.0, subsample=0.8, colsample_bytree=0.8, learning_rate=0.02, n_estimators=2000),
 "M_l63_k4":       dict(base, c=4.0, shrinkage=4.0, subsample=0.8, colsample_bytree=0.8, learning_rate=0.03, max_leaves=63),
}
want=sys.argv[1:] or list(CANDS)
out=Path(__file__).with_name("results_dev_defaults.json")
done=json.loads(out.read_text()) if out.exists() else []
have={(r["cand"],r["did"],r["seed"]) for r in done}
def one(cand,did,seed):
    name,X,y,task=load(did); tr,va,te=split(len(y),seed); t=time.time()
    _,p=fit_predict("sbt_ss",task,CANDS[cand],X[tr],y[tr],Xte=X[te])
    return {"cand":cand,"did":did,"seed":seed,"task":task,"name":name,"time_s":time.time()-t,**scores(task,y[te],p)}
jobs=[(c,d,s) for c in want for d in DEV for s in range(3) if (c,d,s) not in have]
for r in Parallel(n_jobs=6,return_as="generator_unordered")(delayed(one)(*j) for j in jobs):
    done.append(r); out.write_text(json.dumps(done))
# compare to CatBoost / LightGBM defaults on DEV
D=json.load(open("benchmarks/results_tabular_default_v06.json"))
def agg(rows,key,val):
    a=collections.defaultdict(list)
    for r in rows:
        if key(r): a[r["did"]].append(r.get("auc",r.get("r2")))
    return {k:np.mean(v) for k,v in a.items() if len(v)==3}
cat=agg(D,lambda r:r["model"]=="cat",0); lg=agg(D,lambda r:r["model"]=="lgbm",0)
for c in CANDS:
    a=agg(done,lambda r,c=c:r["cand"]==c,0)
    if len(a)<len(DEV): continue
    for nm,ref in (("cat",cat),("lgbm",lg)):
        d=np.array([a[k]-ref[k] for k in DEV])
        print(f"{c:12s} vs {nm:4s}: {(d>1e-4).sum():2d}/{(d<-1e-4).sum():2d} mean {d.mean():+.4f} median {np.median(d):+.4f} p={wilcoxon(d).pvalue:.3f}", end="   ")
    print(f"time {np.median([r['time_s'] for r in done if r['cand']==c]):.0f}s")
