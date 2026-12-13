"""Multiclass comparison (v0.10.0): ScreeningClassifier vs LightGBM / XGBoost
defaults, single-threaded, 3 stratified 70/30 splits per dataset.

Usage: python benchmarks/bench_multiclass.py
"""
import time, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.datasets import load_digits, load_wine, make_classification, fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss, accuracy_score
from ibu_boost import ScreeningClassifier
import lightgbm as lgb, xgboost as xgb
sets = {"digits": load_digits(return_X_y=True), "wine": load_wine(return_X_y=True),
        "synth5": make_classification(6000, 30, n_informative=10, n_classes=5, random_state=0)}
try:
    X, y = fetch_covtype(return_X_y=True); idx = np.random.default_rng(0).choice(len(X), 20000, replace=False)
    sets["covtype20k"] = (X[idx], y[idx])
except Exception as e: print("covtype skip", e)
for name, (X, y) in sets.items():
    out = []
    for seed in range(3):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        for mname, m in [("sbt", ScreeningClassifier(n_jobs=1)), ("lgbm", lgb.LGBMClassifier(verbose=-1, n_jobs=1)),
                         ("xgb", xgb.XGBClassifier(n_jobs=1))]:
            yt = ytr - ytr.min() if mname == "xgb" else ytr
            t = time.perf_counter(); m.fit(Xtr, yt); dt = time.perf_counter() - t
            p = m.predict_proba(Xte)
            out.append((mname, log_loss(yte - (ytr.min() if mname=="xgb" else 0), p, labels=np.unique(yt)), accuracy_score(yte, np.unique(ytr)[p.argmax(1)]), dt))
    print(name, X.shape, len(np.unique(y)), "classes")
    for mname in ["sbt", "lgbm", "xgb"]:
        r = np.array([o[1:] for o in out if o[0] == mname])
        print(f"   {mname:5s} logloss {r[:,0].mean():.4f} acc {r[:,1].mean():.4f} time {r[:,2].mean():.2f}s")
