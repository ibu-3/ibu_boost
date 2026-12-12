# 表形式データ35件での比較

## v0.6.0: ビン分割の修正と、ビン数をそろえた比較

再現方法:
`python benchmarks/bench_tabular.py --mode tuned --n-iter 20 --models lgbm xgb sbt_ss sbt_ssb lgbm_b xgb_b --out benchmarks/results_tabular_tuned_v06.json`
（データごとの数値は [`results_tabular_tuned_v06.md`](results_tabular_tuned_v06.md) と
[`results_tabular_default_v06.md`](results_tabular_default_v06.md)）。
条件は下の v0.5.0 と同じで、LightGBM / XGBoost の行は v0.5.0 の結果をそのまま使い、SBT はすべて再計算しました。

### 何が問題だったか

v0.5.0 の調整後の比較で負けが最も大きかった nyc-taxi（−0.024）について、
LightGBM に SBT のビン（`Binner` の出力）を入力として与えると、LightGBM 自身が 0.027 下がりました。
差のほぼ全部が木の作り方ではなくビン分割から来ていたことになります。

旧 `Binner` は分位点（`np.percentile`）で切り、重複した切れ目を `np.unique` で落としていました。
同じ値が多い特徴量では切れ目がまとまって消え、nyc-taxi のある特徴量は 255 ビンのはずが 181 ビンしかありませんでした。
v0.6.0 では LightGBM と同じ考え方に変えました（`method="greedy"`、既定）。異なる値ごとに件数をならして切り、
1ビンぶん以上の件数がある値には専用のビンを与え、切れ目は隣り合う値の中点に置きます。
旧方式は `Binner(method="quantile")` で残しています。

2番目に負けていた sulfur（−0.016）は別の理由でした。ビン数を 254 / 255 / 256 と変えるだけで
LightGBM の R² が 1 seed 内で 0.78〜0.88 動く、ばらつきの大きいデータです。ここの差は実力差ではありません。

### 結果（調整どうし、20設定のランダム探索）

`_b` は、探索にビン数（SBT は `num_bins`、LightGBM / XGBoost は `max_bin`、いずれも {255, 1023}）を加えたものです。

| 比較 | 勝ち / 負け | 差の中央値 | 差の平均 | Wilcoxon p |
|---|---|---|---|---|
| SBT（新ビン, 255）vs SBT（旧ビン, 255） | 12 / 8 | +0.0000 | +0.0007 | 0.21 |
| SBT（新ビン, 255）vs LightGBM（255） | 12 / 20 | −0.0002 | — | — |
| SBT_b vs LightGBM_b | **17 / 12** | +0.0001 | −0.0003 | 0.68 |
| SBT_b vs XGBoost_b | **25 / 8** | +0.0005 | +0.0017 | 0.02 |
| LightGBM_b vs LightGBM | 18 / 14 | +0.0001 | +0.0007 | 0.60 |

平均順位（6モデル）: SBT_b **2.77**、LightGBM_b 2.89、LightGBM 3.17、SBT 3.51、XGBoost_b 4.26、XGBoost 4.40。

1. **新しいビン分割の効果は、全体ではほぼゼロ。** 効くのは同じ値が多い特徴量を持つデータだけで、
   nyc-taxi の R² は 0.5105 → 0.5319 になり、LightGBM（0.5341）とほぼ同じになりました。
2. **ビン数をそろえると、SBT と LightGBM は統計的に区別できない。** SBT_b は LightGBM_b に 17勝12敗で、
   平均順位も最上位ですが、差の平均は −0.0003、p=0.68 です。「勝った」とは言えず、「並んだ」が正確です。
   XGBoost_b には有意に勝ち越しました（25勝8敗、p=0.02）。
3. **ビン数を増やして効くデータは限られる。** electricity（SBT_b 0.9488、LightGBM_b 0.9511）と
   nyc-taxi（SBT_b 0.5567、LightGBM_b 0.5542）では 255 → 1023 で 0.01〜0.02 伸びます。
   ほかのデータでは変わりません。ビン数を固定した比較では、こうしたデータで結論が入れ替わりえます。
4. **計算時間の差は大きい。** 調整の総計算時間は SBT_b が 23 時間、LightGBM_b が 0.6 時間でした（約40倍）。
   CPU 版のヒストグラム作成がビン数に比例して重くなるためです。

### スクリーニングと縮小は精度に効いているのか（設定の移植実験）

再現方法: `python benchmarks/bench_transfer.py`（結果は [`results_transfer.md`](results_transfer.md)）。

35件 × 3 seed のそれぞれで、LightGBM が調整で選んだ設定（葉の数、学習率、`min_child_samples`、λ、
サブサンプリング）をそのまま SBT leaf-wise に移しました（ビンは 255）。そのうえで、閾値 c と縮小 k だけを変えています。
c=0、k=0 の SBT は、ビン分割と乱数を除けば LightGBM と同じ計算です。

| 設定 | 対 LightGBM（勝ち / 負け） | 対 SBT c=0,k=0（勝ち / 負け） | 差の平均 | Wilcoxon p |
|---|---|---|---|---|
| c=0, k=0 | 11 / 17 | — | — | — |
| c=0.5 | 10 / 16 | 6 / 5 | −0.0003 | 1.00 |
| c=1 | 9 / 20 | 7 / 6 | −0.0002 | 0.92 |
| c=2 | 11 / 17 | 5 / 16 | −0.0006 | 0.02 |
| k=1 | 12 / 16 | 14 / 13 | +0.0001 | 0.62 |
| k=2 | **17 / 15** | **19 / 8** | **+0.0003** | **0.04** |

1. **c=0, k=0 の SBT は LightGBM とほぼ同じ精度です**（差の平均 −0.0007）。
   LightGBM の設定は LightGBM 自身の検証データで選ばれたものなので、移植先がやや不利になるのは想定どおりです。
   木の作り方そのものは同等だと確認できました。
2. **よい設定の上では、スクリーニングの閾値は精度を上げません。** c=0.5 と c=1 は変化なし、
   c=2 は有意に悪化しました（16敗、p=0.02）。スクリーニングが役に立つのは、v0.5.0 で見た
   「調整しないときの過学習よけ」としてだけで、調整後の精度には寄与しません。
3. **James–Stein 縮小（k=2）は、小さいが有意に効きます。** 19勝8敗、差の平均 +0.0003（p=0.04）でした。
   ばらつきの大きい sulfur を除くと +0.0005（p=0.01）です。この効果は LightGBM の設定空間にはありません。

まとめ: 調整後の精度で LightGBM と並べている理由は、木の作り方が同等であることと、縮小の上乗せがあることです。
プロジェクト名にもなっているスクリーニングは、既定値で使うときの安全装置としては意味がありますが、精度の源泉ではありません。

---

## v0.5.0

再現方法:
`python benchmarks/bench_tabular.py --mode default` と `python benchmarks/bench_tabular.py --mode tuned --n-iter 20`
（既定は `--jobs 4`。tuned は SBT 系の各モデルで CPU 約11時間ぶん）

データは Grinsztajn et al. 2022 の表形式ベンチマーク（OpenML study 336 回帰・337 分類）から、
数値特徴量だけのもの 35 件（分類16、回帰19）を使いました。
分割は train = min(1万, 60%)、val = min(5千, 20%)、test = min(5万, 残り) で、seed は3つです。
指標は分類が AUC、回帰が R² で、3 seed の平均を比べます。
データごとの数値は [`results_tabular_default.md`](results_tabular_default.md) と
[`results_tabular_tuned.md`](results_tabular_tuned.md) にあります。

比べたモデル:

| 名前 | 内容 |
|---|---|
| sbt | SBT、通常の木（深さ優先、depth-wise） |
| sbt_lw | SBT、葉優先（`growth="leafwise"`）。tuned では `shrinkage` も探索 |
| sbt_ss | sbt_lw に行・列のサブサンプリング（`subsample`, `colsample_bytree` ∈ U(0.5, 1)）を追加 |
| lgbm | LightGBM 4.7 |
| xgb | XGBoost 3.2 |

- **default**: 各ライブラリの既定値で 100 本。
  SBT は lr 0.1、c=2、λ=1、`min_samples_leaf=20` で、depth-wise は深さ6、leaf-wise は葉31枚です。
  sbt_ss は既定ではサブサンプリングをしないので sbt_lw と同じモデルになり、表から外しました。
- **tuned**: 各モデル20設定のランダム探索です（1つ目は既定値）。
  最大1000本、early stopping 50 で、val の損失が最小の設定を選び、test で評価しました。

### 結果

順位は同点を平均し、勝ち数は同点ならどちらにも数えます。

| | default 平均順位 | default 勝ち | tuned 平均順位 | tuned 勝ち |
|---|---|---|---|---|
| sbt（depth-wise） | 2.80 | 3 | 4.54 | 0 |
| sbt_lw（leaf-wise） | **1.89** | **16** | 3.51 | 0 |
| sbt_ss（leaf-wise + subsampling） | — | — | 2.49 | 10 |
| LightGBM | 2.20 | 9 | **1.71** | **19** |
| XGBoost | 3.11 | 7 | 2.74 | 6 |

LightGBM との1対1（勝ち / 負け / 差 1e-4 以内、差の中央値）:

| | default | tuned |
|---|---|---|
| sbt | 11 / 21 / 3, −0.0004 | 1 / 32 / 2, −0.0036 |
| sbt_lw | **20 / 14 / 1, +0.0001** | 1 / 31 / 3, −0.0019 |
| sbt_ss | — | 12 / 20 / 3, −0.0002 |
| XGBoost | 7 / 27 / 1, −0.0035 | 9 / 24 / 2, −0.0008 |

### わかったこと

1. **既定値どうしなら、SBT leaf-wise がいちばん強い。**
   LightGBM に 20勝14敗です。違いは主にスクリーニングの閾値（c=2）で、
   調整しない状態でも木が育ちすぎず、小さくノイズの多いデータで過学習しにくくなります。
   ただし差の中央値は +0.0001 で、「調整なしでも安全」程度の差です。
2. **調整どうしでは LightGBM が勝つ。ただし差はかなり縮まった。**
   サブサンプリングを入れる前（sbt_lw）は 1勝31敗でした。入れた後（sbt_ss）は 12勝20敗、
   差の中央値は −0.0002 です。XGBoost には 21勝12敗で勝ち越しました。
   調整後の LightGBM が選んだ値も subsample ≈ 0.77、colsample ≈ 0.81 で、
   sbt_ss が選んだ値（0.74、0.79）とほぼ同じです。調整後の差の大部分は、
   木の分割法の差ではなく、サブサンプリングの有無から来ていました。
3. **負けが大きいデータは偏っている。** nyc-taxi（−0.024）、wine_quality（−0.020）、sulfur（−0.016）、
   eye_movements（−0.014）、covertype（−0.011）です。どれも細かい交互作用が効くデータで、
   LightGBM は葉を多く（多くは 100〜226 枚）選んでいました。sbt_ss は葉 15〜78 枚の設定が多く選ばれています。
   原因はまだ切り分けていません。候補は2つあります。
   (a) sbt_ss は c と shrinkage のぶん探索空間が広く、20 設定ではよい設定に届きにくい。
   (b) 閾値が後半ラウンドの分割を止め、early stopping と相性が悪い。
   (b) を示すデータとして、California では c=0 なら LightGBM と同等（RMSE 0.4514 対 0.4516）、
   c=2 + early stopping では 0.4637 でした。
4. **soft shrinkage（James–Stein）は調整でよく選ばれる。**
   子ノードの値を `parent + w·(child − parent)`、`w = max(0, 1 − k/x)` で親に寄せる方式です。
   sbt_lw の探索で選ばれた設定の約7割が shrinkage > 0 でした。
   ノイズの多い Friedman（n=500、noise=5）では、c=0、k=2 で LightGBM に勝ちました（RMSE 5.544 対 5.594）。
   一方、California では悪化します（0.4577）。

### 速さ

tuned の総計算時間は、SBT 系が各10〜12時間、LightGBM が0.8時間、XGBoost が1.0時間でした。
小さいデータ（1万件以下）では、Python 側の1ラウンドあたりのオーバーヘッドが支配的です。
精度で勝てるかを確かめる段階なので、今回はここには手を入れていません。

### 次にやること

- 上の (a)・(b) の切り分け。探索回数を増やす実験と、c を固定する実験。
- 閾値と early stopping の相性。c をラウンドごとに緩める（またはサブサンプリング時の閾値を補正する）。
- 探索空間をそろえる。今の sbt_ss は LightGBM にある `min_child_weight` や L1 正則化を持っていません。
- 1万件を超えるデータでの tuned 比較。
