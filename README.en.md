# Screening Boosted Trees (`ibu_boost`)

[日本語](README.md) | English

An experimental port of the *screening* mechanism from
["Screening Is Enough"](https://arxiv.org/abs/2604.01178) (Nakanishi 2026) —
originally a Transformer attention primitive — into GBDT split selection.
Compiled (numba) CPU kernels with a NumPy reference fallback, plus Triton
GPU kernels, with end-to-end numerical consistency tests.

**This is a research prototype.** Its selling point is being strong
*without tuning*: with no arguments (v0.7.0), on 17 held-out tabular
datasets it out-ranks the CatBoost, LightGBM and XGBoost defaults and is
statistically indistinguishable from a 20-config tuned LightGBM. Median
fit time is 1.35 s with every library's default threading — below
CatBoost (2.6 s), above LightGBM (0.33 s) and XGBoost (0.17 s) (v0.9.0). What it offers is a different way of asking the split-selection
question: instead of picking the relatively best candidate, each candidate
is scored by an absolute relevance value, and a node where all candidates
fall below threshold becomes a leaf — no `min_gain_to_split` heuristic.

## The idea, briefly

The Multiscreen paper observes that softmax attention can only express
*relative* relevance between keys: every key always receives some attention
mass, even when no key is genuinely relevant. The paper replaces softmax
with a *screening transform* that produces an absolute, bounded similarity
per (query, key) and then applies an explicit threshold.

GBDT split selection has the same shape. Standard gradient boosting picks
`argmax(gain)` over all (feature, bin) candidates and emits a split even
when the best gain is tiny. The screening transform, applied to gains
rather than attention scores, gives an analogous absolute rejection:

```
raw_gain  = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G_total²/(H_total+λ)
norm_gain = raw_gain / H_total          # N-invariant normalisation
s         = 1 − exp(−norm_gain / τ)    # bounded similarity ∈ [0, 1)
ρ         = max(1 − r·(1−s), 0)²       # Trim-and-Square
```

A node where `max(ρ) == 0` emits no split. Parameters
`τ = exp(s_w) + ε` and `r = exp(s_r) + 1` are stored in log space (see
`ScreeningParams`). They are currently fixed scalars; the closed-form
gradients `∂ρ/∂s_w` and `∂ρ/∂s_r` are already implemented in
`screening_split.py` for a future differentiable-surrogate experiment
(see [Open questions](#open-questions)).

Whether absolute-threshold rejection is genuinely useful for GBDT, or
whether it mostly recovers what `min_gain_to_split` already does with
extra steps, is the actual research question. The current results
suggest "useful for diagnostics and on regression, unclear on
classification" — see the benchmark and the h-normalisation write-up
below.

## Install

```bash
pip install ibu-boost            # CPU (numba kernels)
pip install "ibu-boost[triton]"  # + GPU Triton kernels (CUDA)
```

**Windows GPU**: installs `triton-windows` automatically — same API as
upstream Triton.

## Quick start

```python
from ibu_boost import ScreeningBooster
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import numpy as np

X, y = fetch_california_housing(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)

model = ScreeningBooster()          # tuning-free defaults; device="cuda" for Triton
model.fit(X_tr, y_tr.astype("float32"))
preds = model.predict(X_te)
rmse = float(np.sqrt(np.mean((y_te - preds) ** 2)))
print(f"RMSE: {rmse:.4f}")
print(f"Mean accept_rate: {model.mean_accept_rate():.1%}")
```

scikit-learn estimators (v0.10.0) pass sklearn's `check_estimator` and work
with `cross_val_score`, `GridSearchCV`, `Pipeline` and `clone`; pandas
DataFrames are accepted as-is:

```python
from ibu_boost import ScreeningClassifier, ScreeningRegressor

clf = ScreeningClassifier().fit(X_tr, y_tr)   # any labels; 3+ classes -> softmax
proba = clf.predict_proba(X_te)               # [n, n_classes]
reg = ScreeningRegressor().fit(df_tr, y_tr)   # DataFrame, string / category columns too
reg.save("model.ibu")                         # ibu_boost.load("model.ibu")
```

## Benchmarks

All benchmarks use matched hyperparameters across models:
`n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `lambda=1.0`,
`min_samples_leaf=20`, `num_bins=255`. 3-seed mean ± std on fixed 80/20
splits. Full per-milestone details in
[`benchmarks/REPORT.md`](benchmarks/REPORT.md),
[`REPORT_M3.md`](benchmarks/REPORT_M3.md),
[`REPORT_M4.md`](benchmarks/REPORT_M4.md),
[`REPORT_M6.md`](benchmarks/REPORT_M6.md).

### Regression — California Housing (N=20,640, F=8)

Non-oblivious tree, NumPy backend:

| Model | RMSE | Train time |
|-------|------|------------|
| **ScreeningBooster** | 0.4697 ± 0.0064 | 3.4 s |
| LightGBM 4.x | 0.4711 ± 0.0042 | 0.8 s |
| XGBoost 2.x | 0.4713 ± 0.0047 | 0.2 s |

SBT matches LightGBM within seed noise. The training-time gap (~8×
slower) is mostly because SBT is pure NumPy/Python while LightGBM and
XGBoost are C++; see GPU section below.

### Binary classification — Adult / Census Income (N=48,842, F=14)

| Model | AUC-ROC | Accuracy | accept_rate |
|-------|---------|----------|-------------|
| **SBT non-oblivious** | 0.9279 ± 0.0007 | 0.874 | 11.6% |
| **SBT oblivious** | 0.9216 ± 0.0008 | 0.867 | 13.5% |
| LightGBM | 0.9281 ± 0.0007 | 0.874 | — |
| XGBoost | 0.9251 ± 0.0009 | 0.872 | — |

### Binary classification — Titanic (N=1,309, F=6)

| Model | AUC-ROC | Accuracy |
|-------|---------|----------|
| **SBT non-oblivious** | 0.8765 ± 0.0198 | 0.823 |
| **SBT oblivious** | 0.8732 ± 0.0141 | 0.814 |
| LightGBM | 0.8689 ± 0.0183 | 0.824 |
| XGBoost | 0.8704 ± 0.0183 | 0.810 |

Classification results before v0.1.1 (AUC 0.78 / 0.83 on Adult, a ~10pp
gap) were caused by two implementation bugs, not by screening itself —
see [The 10pp gap was two bugs](#the-10pp-gap-was-two-bugs-v011).

### GPU speedup — California Housing, oblivious mode

Warm Triton cache (first run adds ~1.5 s of JIT compilation); torch 2.11 + triton-windows 3.9.

| Backend | RMSE | Train time | Speedup |
|---------|------|------------|---------|
| NumPy (CPU) | 0.5238 ± 0.0042 | 2.41 s | 1× |
| **Triton (RTX 4060 Ti)** | **0.5238 ± 0.0042** | **1.64 s** | **1.47×** |

RMSE is numerically identical across backends (atol < 1e-3, enforced by
`tests/test_triton_consistency.py`).

### Kernel-level speedup

For a single node's full pipeline (histogram + missing stats + screening),
N=65536, F=8, B=255, 10% missing:

| Backend | Time / call | Speedup |
|---------|-------------|---------|
| NumPy (CPU) | 17.9 ms | 1× |
| **Triton (RTX 4060 Ti)** | 0.38 ms | **47×** |

The kernel-level speedup (47×; 51× was measured with older torch/Triton)
is much larger than the end-to-end speedup (1.47×; the CPU path got ~3×
faster in v0.1.2 via `np.bincount` histograms) because Python-side overhead — sample routing, leaf
value computation, tensor slicing — still runs on CPU. See
[`REPORT_M6.md`](benchmarks/REPORT_M6.md) for the full breakdown.

## The h-normalisation story (M3 → M4)

Included here as a write-up because it changed the implementation
substantially and illustrates how screening interacts with the loss
function.

Initial classification results (M3) were poor: non-oblivious AUC on
Adult was 0.7209. Investigation revealed that the screening transform's
per-node normalisation by `H_total` had been calibrated for MSE, where
`h_i = 1` and therefore `H_total = N_node`. In binary cross-entropy,
`h_i = p(1−p) ≤ 0.25`, so `H_total ≈ 0.25 × N_node` — about 4× smaller
than the calibration assumed. This pushed `norm_gain` ~4× higher than
its calibrated range, effectively loosening the screening threshold
beyond its intended operating point.

**Fix**: normalise `h` per node to mean = 1 before computing `H_total`.

Result on Adult, non-oblivious tree:

| | AUC | Std across seeds |
|---|---|---|
| M3 (no h normalisation) | 0.7209 | 0.0232 |
| M4 (per-node h mean = 1) | **0.7784** | **0.0039** |
| Delta | **+5.75pp** | **6× more stable** |

Oblivious tree AUC didn't move, suggesting per-level histogram
aggregation already partially absorbed the issue.

The remaining ~10pp gap to LightGBM after this fix turned out to be two
bugs — see the next section.

## The 10pp gap was two bugs (v0.1.1)

1. **Train/predict routing mismatch.** Training routes samples by bin
   index, and the binner uses `searchsorted(side="right")`, so a value
   exactly equal to a bin edge belongs to the *upper* bin (right child).
   `predict()` used `x <= threshold → left`, sending those samples left.
   On discrete / ordinal-encoded features quantile edges coincide with
   data values, so on Adult **62.6% of training rows** reached a different
   leaf at predict time than during fit.
2. **Binner merged the top two values of low-cardinality features.**
   Edges were `unique(percentiles)` including min and max, giving `k−1`
   bins for `k` distinct values. Binary features (`sex` on both Titanic
   and Adult) had a single bin and could never be split on. Low-cardinality
   features now get one bin per value, LightGBM-style.

Effect on Adult AUC (3-seed mean):

| | v0.1.0 | + routing fix | + binning fix |
|---|---|---|---|
| SBT non-oblivious | 0.7784 | 0.9190 | **0.9244** |
| SBT oblivious | 0.8261 | 0.9135 | **0.9177** |

Regression on California Housing (continuous features) was essentially
unaffected. Both bugs are covered by `tests/test_routing_consistency.py`
and `tests/test_binning.py`.

## Split selection fixes (v0.1.2)

1. **`min_samples_leaf` is enforced when selecting a candidate**, not after.
   Previously, if the max-gain split violated it the node became a leaf even
   when valid candidates existed; on noisy data trees averaged 2.4 leaves at
   `max_depth=6`. Now invalid candidates are masked (LightGBM-style).
2. **Selection by normalised gain, not ρ.** ρ saturates to 1.0 in float32 for
   small τ, so `argmax(ρ)` could pick a non-maximal split; `1 − s` is also now
   computed as `exp(−norm_gain/τ)` to avoid cancellation.
3. **`np.bincount` histograms**: ~3× faster CPU path.

California RMSE 0.4894 → 0.4832. Titanic AUC dropped 0.8807 → 0.8688: the
earlier value most likely benefited from the accidental shallow trees acting
as regularisation on 1.3k rows.

## n-aware (χ²) screening threshold (v0.2.0)

The original design thresholds the *fraction* of the node's (standardised)
gradient variance a split explains, which is N-invariant by construction —
but the fraction needed to beat noise shrinks as ~1/n_node, so a fixed
fraction is too strict on large nodes. `gain_mode="chi2"` thresholds the
raw standardised gain instead (≈ χ²₁ under the null), so the required
fraction becomes c/n_node. `ScreeningBooster` now defaults to
`ScreeningParams.from_threshold(2.0, gain_mode="chi2")`.

| | California RMSE | Adult AUC |
|---|---|---|
| old default (fraction, t≈3.4e-4) | 0.4832 | 0.9249 |
| chi2 c=0 (no screening) | 0.4723 | 0.9279 |
| **chi2 c=2 (new default)** | **0.4715** | **0.9279** |

Most of the gain on full data comes from dropping the old fraction
threshold, which rejected useful splits on large nodes. On 8 small/noisy
datasets, a fixed c=2 lowers test loss by ~3% on average vs. no screening
(worst case +2.7%), and the same c is best on the full datasets — one
default transfers across dataset sizes. Details:
[`REPORT_screening_value.md`](benchmarks/REPORT_screening_value.md) (Japanese).

### Tuning-free defaults on 17 held-out datasets (v0.7.0)

The default configuration was chosen on the other 18 datasets only; these
17 were never looked at while choosing it.

| SBT defaults vs | win / loss | mean diff | Wilcoxon p |
|---|---|---|---|
| CatBoost defaults | 12 / 5 | +0.0017 | 0.19 |
| LightGBM defaults | 15 / 1 | +0.0052 | <0.001 |
| XGBoost defaults | 17 / 0 | +0.0138 | <0.001 |
| LightGBM tuned (20 configs, +5k validation rows) | 7 / 10 | −0.0047 | 0.21 |

Mean rank among defaults: **SBT 1.41**, CatBoost 2.06, LightGBM 2.76,
XGBoost 3.76. Not a significant win over CatBoost. Median fit time
(v0.9.0): single-threaded SBT 2.1 s, CatBoost 6.5 s, LightGBM 0.2 s; with
default threading SBT 1.35 s, CatBoost 2.6 s, LightGBM 0.33 s, XGBoost
0.17 s (SBT was 43 s in v0.7.0).

### 35 tabular datasets, tuned vs tuned (Grinsztajn et al. 2022, v0.6.0)

Tuned with 20 random configs per model, the bin count (255 / 1023) included
in every model's search:

| | tuned: mean rank | vs LightGBM (win / loss) |
|---|---|---|
| SBT leaf-wise + subsampling | **2.77** | 17 / 12 (p=0.68) |
| LightGBM | 2.89 | — |
| XGBoost | 4.26 | 6 / 24 |

With matched bin counts SBT and LightGBM are statistically
indistinguishable (mean gap −0.0003); SBT beats XGBoost (p=0.02). Most of
the v0.5.0 tuned gap came from a binning defect — percentile cuts lost bins
on features with many tied values — fixed in v0.6.0 with LightGBM-style
greedy binning. SBT still needs ~40× the CPU time.
Details: [`REPORT_tabular.md`](benchmarks/REPORT_tabular.md) (Japanese).

## Key features

- **Absolute split rejection**: `max(ρ) == 0` → node becomes a leaf
  automatically. No `min_gain_to_split` hyperparameter, although
  `(s_w, s_r)` are themselves tunable and function as soft equivalents.
- **Oblivious tree mode** (`tree_type="oblivious"`): CatBoost-style
  symmetric splits — all nodes at a depth share one `(feature, bin)`.
  Faster GPU aggregation; better AUC on classification in current
  experiments.
- **Non-oblivious mode** (`tree_type="non_oblivious"`): each node
  selects its best split independently. Standard GBDT structure.
- **Missing-value handling**: XGBoost-style learned default direction
  per split — each candidate evaluates both miss-left and miss-right,
  picks the higher gain.
- **Binary classification** (`objective="binary"`): log-loss with
  sigmoid output.
- **Multiclass** (`objective="multiclass"`, y in 0..K-1): softmax
  cross-entropy, one tree per class per round. On digits, wine, a
  5-class synthetic set and a 20k covertype sample it has lower log-loss
  and higher accuracy than LightGBM / XGBoost defaults
  (`benchmarks/bench_multiclass.py`), at K x the fit time.
- **scikit-learn API**: `ScreeningRegressor` / `ScreeningClassifier`
  (pass `check_estimator`), pandas DataFrame input (numeric, bool and
  nullable columns; `feature_names_in_`).
- **Categorical features** (`categorical_features="auto"`): string /
  category columns of a DataFrame are encoded automatically (ordinal codes
  up to 32 levels, out-of-fold target statistics + frequency above). On 28
  datasets: 25-3 vs LightGBM, 27-1 vs XGBoost, 16-12 vs CatBoost
  (`benchmarks/REPORT_categorical.md`). `categorical_pairs=True` also
  encodes every pair of categorical columns (for interactions between
  ID-like columns; Amazon employee access AUC 0.788 -> 0.810).
- **Save / load**: `model.save(path)`, `ibu_boost.load(path)` (a pickle:
  load trusted files only).
- **Sample weights**: `fit(X, y, sample_weight=w)` scales gradients and
  hessians (as in XGBoost / LightGBM); `min_samples_leaf` still counts rows.
- **Feature importances**: `feature_importances_` (total screened,
  standardised split gain, normalised) and `feature_importance("split")`.
- **Screening diagnostics**: `model.mean_accept_rate()` reports the
  fraction of split candidates accepted. Useful for catching
  over-rejection (all splits killed → tree degenerates to root) and
  under-rejection (screening is a no-op).
- **ScreeningParamSearch**: K-fold grid search over `(s_w, s_r)`.
  Because these parameters enter only post-histogram, tuning them
  requires no kernel changes.
- **numba CPU kernels**: histogram build, split search, the whole
  leaf-wise tree growth and prediction are compiled
  (`IBU_BOOST_NO_NUMBA=1` falls back to the NumPy reference). `n_jobs`
  splits features across threads (default: 1, 4 or 8 by histogram size);
  the model does not depend on it.
- **Triton GPU kernels**: fused histogram scatter + screening
  transform; batched multi-node dispatch; full GPU pipeline with
  `X`, `g`, `h` pre-loaded and on-device gradient normalisation.

## Parameters

```python
# v0.7.0 defaults (tree_type="non_oblivious"); None-valued ones resolve to the
# pre-0.7 values (depth-wise, depth 6, c=2, no shrinkage/subsampling) for "oblivious"
ScreeningBooster(
    n_estimators    = 1000,         # boosting rounds
    learning_rate   = 0.03,
    max_depth       = None,         # 64 for leaf-wise growth, else 6
    min_samples_leaf = 20,
    num_bins        = 255,          # greedy equal-count bins per feature
    params          = None,         # chi2 screening, c=4 (c=2 for oblivious); or "auto"
    tree_type       = "non_oblivious",  # or "oblivious"
    objective       = "regression", # or "binary", "multiclass"
    device          = "cpu",        # or "cuda"
    growth          = None,         # "leafwise" (best-first) or "depthwise"
    max_leaves      = 63,           # leafwise leaf budget
    shrinkage       = None,         # James-Stein k=4: child = parent + max(0, 1-k/x)*(child-parent)
    subsample       = None,         # 0.8: row fraction per tree
    colsample_bytree = None,        # 0.8: feature fraction per tree
    early_stopping_rounds = None,   # uses eval_set; model truncated to best_iteration_
)
```

## Open questions

These are unresolved and are the natural next directions.

1. **Does screening add anything over plain argmax-gain?** Partly answered
   in v0.2.0: on small, noisy data the χ² threshold regularises about as
   well as a tuned `min_gain_to_split`, with one default that transfers
   across dataset sizes. There is no evidence yet that it improves accuracy
   on large data.

2. **Speed at scale.** v0.4.0 added histogram subtraction and GPU-side
   sample routing (covertype on GPU: 65.7 s → 10.7 s, identical
   predictions). On small data per-round Python overhead still dominates
   ([`REPORT_large.md`](benchmarks/REPORT_large.md), Japanese).

3. **Learned threshold.** Implemented as `params="auto"` (v0.3.0): since the
   threshold never changes which split is chosen, a tree grown with
   threshold c equals the unthresholded tree pruned at c, so every c is
   evaluated on validation data without regrowing. The threshold used is the
   median of the per-round best c over the last 10 rounds. In one fit it
   gets most of the benefit of a 9-fit grid search on small/noisy data, but
   loses to fixed c=2 on large data (20% of rows go to validation), so it
   is not the default.

4. **Do screening and shrinkage help accuracy?** Partly answered (v0.6.0):
   refitting SBT on LightGBM's tuned configs and varying only c and k, the
   threshold c adds nothing (c=2 is significantly worse), while James–Stein
   shrinkage k=2 helps slightly but significantly (19–8, +0.0003, p=0.04).
   Screening is a safeguard for untuned use; the accuracy edge is shrinkage.

Contributions, criticism, and counter-experiments are all welcome.

## Milestones

| Milestone | Status |
|-----------|--------|
| M0: NumPy reference + Triton skeleton | ✅ |
| M1: Single regression tree + diagnostics | ✅ |
| M2: Triton numerical consistency + LightGBM/XGBoost benchmark | ✅ |
| M3: Oblivious tree + binary classification | ✅ |
| M4: h normalisation + ScreeningParamSearch (K-fold grid tuner) | ✅ |
| M5: Missing value handling (XGBoost-style default direction) | ✅ |
| M6: Triton GPU kernels (histogram + screening fused) | ✅ |
| M7: Batched multi-node GPU dispatch + full GPU pipeline (3.15× E2E) | ✅ |
| v0.1.1: Fix predict routing + low-cardinality binning (Adult AUC 0.78 → 0.92) | ✅ |
| v0.1.2: Candidate-level min_samples_leaf, gain-based selection, bincount histograms | ✅ |
| v0.2.0: n-aware χ² screening threshold as default (California RMSE 0.4832 → 0.4715) | ✅ |
| v0.2.1: Training 5–6× faster (no per-round re-traversal, vectorised predict, batched histograms) | ✅ |
| v0.2.2: Large-scale benchmark (Higgs, covertype, 2M rows) | ✅ |
| v0.3.0: Learned threshold (`params="auto"`, prune-based) | ✅ |
| v0.3.1: Hessian-consistent gradient normalisation (split ranking = XGBoost gain) | ✅ |
| v0.7.0: Tuning-free defaults, chosen on DEV, validated on 17 held-out datasets | ✅ |
| v0.8.0: numba CPU kernels — default fit 43 s → 3.8 s median, accuracy unchanged | ✅ |
| v0.9.0: leaner split search, no subsample copies, `n_jobs` threads — 2.1 s single-thread, 1.35 s default | ✅ |
| v0.10.0: scikit-learn estimators, pandas input, multiclass (softmax) | ✅ |
| v0.11.0: sample weights, categorical features, save / load | ✅ |
| v0.12.0: `categorical_pairs` (pairwise categorical combinations, opt-in) | ✅ |

## License

MIT © 2026 ibu_3 (ibusan100)
