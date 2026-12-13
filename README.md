# Screening Boosted Trees (`ibu_boost`)

日本語 | [English](README.en.md)

論文 ["Screening Is Enough"](https://arxiv.org/abs/2604.01178)（Nakanishi 2026）の
**スクリーニング変換**を、GBDT の分割選択に持ち込んだ実験的な実装です。
NumPy による参照実装と、Triton による GPU カーネルの2本立てです。

研究用のプロトタイプであり、LightGBM / XGBoost の代わりになるものではありません。

## アイデア

通常の GBDT は、候補の中から「相対的に一番良い」分割（`argmax(gain)`）を選び、
ゲインがごく小さくても分割します。本手法では各候補に**絶対的な関連度** ρ を付け、
全候補が閾値を下回るノードは分割せずに葉にします。`min_gain_to_split` は不要です。

```
raw_gain  = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)   # 勾配はノード内で標準化済み
x         = raw_gain          (gain_mode="chi2"、既定)
          = raw_gain / H      (gain_mode="fraction"、説明できる分散の割合)
s         = 1 − exp(−x / τ)                         # [0, 1) に収める
ρ         = max(1 − r·(1−s), 0)²                    # Trim-and-Square。max(ρ)=0 なら分割しない
```

`τ = exp(s_w) + ε`、`r = exp(s_r) + 1`。ρ > 0 となるのは x > `t = τ·ln(r)` のときなので、
**スクリーニングは「ゲイン最大の分割を選び、x が閾値 t を下回れば分割しない」と同じ操作**になり、
`(s_w, s_r)` は t を通してしか効きません。

既定の `chi2` モードでは、閾値を超えるのに必要な「説明できる分散の割合」が c/n_node になり、
ノードが大きいほど小さな効果でも分割します。そのため、データの大きさにも目的変数のスケールにも
左右されずに同じ閾値 c=2 を使えます。

## インストール

```bash
pip install ibu-boost            # NumPy 版
pip install "ibu-boost[triton]"  # GPU 版（CUDA。Windows では triton-windows が入る）
```

## 使い方

```python
from ibu_boost import ScreeningBooster

model = ScreeningBooster(
    n_estimators=100, learning_rate=0.1, max_depth=6,
    tree_type="oblivious",    # または "non_oblivious"
    objective="regression",   # または "binary"
    device="cuda",            # または "cpu"
)
model.fit(X_train, y_train)
pred = model.predict(X_test)          # 二値分類なら predict_proba()
print(model.mean_accept_rate())       # スクリーニングを通過した候補の割合
```

主なパラメータ: `min_samples_leaf=20`, `num_bins=255`,
`params=ScreeningParams.from_threshold(2.0, gain_mode="chi2")`（既定）。
閾値を強めたいとき（小さくノイズの多いデータ）は c を 4〜8 にします。
`params="auto"` にすると、検証データ（`fit(X, y, eval_set=(X_val, y_val))`、
省略時は学習データの20%）を使って、ラウンドごとに閾値を学習します。

v0.5.0 で追加したパラメータ（`tree_type="non_oblivious"` のみ）:

- `growth="leafwise"`, `max_leaves=31`: LightGBM と同じ葉優先の成長
- `shrinkage=k`: 子の値を `parent + w·(child − parent)`、`w = max(0, 1 − k/x)` で親に寄せる（James–Stein 型）
- `subsample`, `colsample_bytree`: 木ごとの行・列のサブサンプリング
- `early_stopping_rounds`: `eval_set` の損失で打ち切り、`best_iteration_` で切り詰め

## ベンチマーク

条件はすべて共通で、`n_estimators=100, max_depth=6, lr=0.1, λ=1, min_samples_leaf=20`。
80/20 分割で 3 seed の平均を取っています。

| データセット | 指標 | SBT（通常の木） | SBT（oblivious） | LightGBM | XGBoost |
|---|---|---|---|---|---|
| Adult（N=48,842） | AUC | **0.9280** | 0.9216 | 0.9281 | 0.9251 |
| Titanic（N=1,309） | AUC | **0.8757** | 0.8732 | 0.8689 | 0.8704 |
| California Housing（N=20,640） | RMSE | **0.4697** | — | 0.4711 | 0.4713 |

LightGBM / XGBoost とほぼ同じ精度です（Titanic の差は seed 間のばらつき ±0.02 の範囲内）。

**GPU（RTX 4060 Ti、California Housing、oblivious）**

| | CPU（NumPy） | GPU（Triton） | 倍率 |
|---|---|---|---|
| 学習全体 | 2.41 s | 1.64 s | 1.47× |
| カーネル単体（N=65536, F=8） | 17.9 ms | 0.38 ms | 47× |

CPU と GPU の予測結果は一致します（`tests/test_triton_consistency.py` で確認）。
学習全体の倍率がカーネル単体より小さいのは、サンプルの振り分けや葉の値の計算が
まだ CPU 側の Python で動いているためです。

**表形式データ35件（Grinsztajn et al. 2022、v0.6.0）**

調整は各モデル20設定のランダム探索で、ビン数（255 / 1023）も探索に含めています。

| | 調整どうし: 平均順位 | 対 LightGBM（勝ち / 負け） |
|---|---|---|
| SBT leaf-wise + サブサンプリング | **2.77** | 17 / 12（p=0.68） |
| LightGBM | 2.89 | — |
| XGBoost | 4.26 | 6 / 24 |

ビン数をそろえると、SBT と LightGBM は統計的に区別できません（差の平均 −0.0003）。XGBoost には有意に勝ち越します。
既定値どうしでも SBT leaf-wise が平均順位1位です（LightGBM に 16勝16敗）。
v0.5.0 で調整後に負けていた分は、主にビン分割の欠陥（同じ値が多い特徴量でビンが減る）が原因で、v0.6.0 で直しました。
ただし計算時間は LightGBM の約40倍かかります。詳細は [`REPORT_tabular.md`](benchmarks/REPORT_tabular.md) にあります。

## 機能

- **絶対閾値による分割の打ち切り**: ρ がすべて 0 なら、そのノードは葉になる
- **2種類の木**: 通常の木と、oblivious 木（CatBoost 型の対称木）
- **欠損値**: 欠損を左右どちらへ送るかを分割ごとに学習（XGBoost と同じ方式）
- **目的関数**: 回帰（MSE）と二値分類（log-loss）
- **診断**: `mean_accept_rate()` で、スクリーニングが効きすぎていないか・効いていないかを確認できる
- **`ScreeningParamSearch`**: `(s_w, s_r)` を K-fold のグリッドサーチで調整する
- **Triton GPU カーネル**: ヒストグラム作成とスクリーニングを1つのカーネルで実行し、複数ノードをまとめて処理する

## これまでの経緯

- **M4: ヘッセ行列の正規化。** 二値分類では `h = p(1−p) ≤ 0.25` なので、
  回帰向けに合わせた閾値がずれていました。ノードごとに h の平均が 1 になるよう
  正規化して解消しました（Adult の AUC が 0.72 → 0.78）。
- **v0.1.1: 分類の精度差はバグ2つが原因でした。**
  1. 境界値ちょうどのサンプルが、学習時と予測時で逆の子ノードに振り分けられていた
     （Adult では学習データの 62.6% が影響を受けていた）
  2. 値の種類が少ない特徴量で、上位2つの値が同じビンにまとめられていた
     （性別などの2値特徴量で一度も分割できなかった）

  修正後、Adult の AUC は 0.78 → **0.92** になりました。
- **v0.1.2: 分割選択の修正。**
  1. ゲイン最大の分割が `min_samples_leaf` を満たさないと、次点の候補を探さずに
     ノードを葉にしていた（ノイズのあるデータでは木の葉が平均2.4枚しかできなかった）。
     LightGBM と同様に、条件を満たさない候補を最初から除外するようにした
  2. τ が小さいと float32 で ρ が 1.0 に張り付き、ゲイン最大でない分割が選ばれていた。
     選択はゲインで行い、ρ は採否の判定だけに使うようにした
  3. ヒストグラムの作成を `np.bincount` で書き直し、CPU 版が約3倍速くなった

  California の RMSE は 0.4894 → 0.4832 になりました。Titanic の AUC は 0.8807 → 0.8688 に
  下がっています。以前の値は、木が浅く止まっていたことが小さいデータで正則化として
  たまたま効いていたためと考えられます。
- **v0.2.0: χ² 型の閾値を既定に。** 閾値を「説明できる分散の割合」で一定にする元の設計は、
  大きなデータでは有用な分割まで弾いていました。閾値をノードの大きさに応じて変わる形
  （`gain_mode="chi2"`、c=2）にしたところ、California の RMSE は 0.4832 → **0.4715**、
  Adult の AUC は 0.9249 → **0.9279** になりました。ただしこの改善の大部分は、旧既定の閾値を
  やめたことによるものです。chi2 の閾値自体は、小さくノイズの多いデータで約3%効きます。
  詳細は [`REPORT_screening_value.md`](benchmarks/REPORT_screening_value.md) にあります。
- **v0.2.1: 学習の高速化。** 学習時間の約8割が、ブースティングの各ラウンドで学習データを
  1件ずつ Python のループで木に通す `predict` でした。学習中は木を作るときの振り分け結果を
  そのまま使い、`predict` もベクトル化しました。あわせてヒストグラムをバッチ単位でまとめて作り、
  GPU からの結果転送も1回にまとめました。California は 19.9秒 → **3.3秒**、Adult は 51秒 → **9.6秒**
  （CPU、通常の木）になり、精度は変わりません。

詳細は [`benchmarks/`](benchmarks/) 内の各 REPORT と [English README](README.en.md) を参照してください。

## 未解決の課題

1. **スクリーニングは argmax-gain より役に立つのか。** 部分的には答えが出ました（v0.2.0）。
   小さくノイズの多いデータでは、`min_gain_to_split` と同程度に過学習を抑え、
   しかも1つの既定値をデータの大きさに関係なく使えます。
   一方、大きなデータで精度を上げるという証拠はまだありません。
2. **大規模データでの速度。** v0.4.0 でヒストグラムの引き算と GPU 上でのサンプル振り分けを入れ、
   covertype（GPU）は 65.7秒 → 10.7秒になりました（[`REPORT_large.md`](benchmarks/REPORT_large.md)）。
   小さいデータでは、Python 側のオーバーヘッドがまだ大きいです。
3. **閾値の学習。** `params="auto"` として実装しました（v0.3.0）。木を作り直さずに、切り詰めだけで
   各閾値を厳密に評価できます。1回の学習でグリッド探索の大半の効果を得られますが、大きなデータでは
   固定の c=2 のほうが良いので、既定にはしていません。
4. **スクリーニングと縮小は精度に効いているのか。** 部分的に答えが出ました（v0.6.0）。LightGBM の調整済み設定の上で
   c と k だけを変えると、閾値 c は精度を上げず（c=2 は有意に悪化）、James–Stein 縮小 k=2 は小さいが有意に効きました
   （19勝8敗、+0.0003、p=0.04）。スクリーニングは調整なしで使うときの過学習よけで、精度の源泉は縮小のほうです。

## 開発

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"     # Linux/macOS は .venv/bin/python
.venv/Scripts/python -m pytest -q
# GPU テストも動かす場合（CUDA 12.8 の例）
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python -m pip install -e ".[triton]"
```

## ライセンス

MIT © 2026 ibu_3 (ibusan100)
