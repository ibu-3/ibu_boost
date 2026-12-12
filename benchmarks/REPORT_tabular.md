# 表形式データ35件での比較（v0.5.0）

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

## 結果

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

## わかったこと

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

## 速さ

tuned の総計算時間は、SBT 系が各10〜12時間、LightGBM が0.8時間、XGBoost が1.0時間でした。
小さいデータ（1万件以下）では、Python 側の1ラウンドあたりのオーバーヘッドが支配的です。
精度で勝てるかを確かめる段階なので、今回はここには手を入れていません。

## 次にやること

- 上の (a)・(b) の切り分け。探索回数を増やす実験と、c を固定する実験。
- 閾値と early stopping の相性。c をラウンドごとに緩める（またはサブサンプリング時の閾値を補正する）。
- 探索空間をそろえる。今の sbt_ss は LightGBM にある `min_child_weight` や L1 正則化を持っていません。
- 1万件を超えるデータでの tuned 比較。
