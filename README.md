# Screening Boosted Trees (`ibu_boost`)

日本語 | [English](README.en.md)

論文 ["Screening Is Enough"](https://arxiv.org/abs/2604.01178)（Nakanishi 2026）の
**スクリーニング変換**を、GBDT の分割選択に持ち込んだ実験的な実装です。
CPU は numba でコンパイルしたカーネル（numba がなければ NumPy の参照実装）、GPU は Triton カーネルで動きます。

研究用のプロトタイプです。売りは**調整なしで強い**ことで、既定値のままで、表形式データの評価用データセット（17件）では
CatBoost / LightGBM / XGBoost の既定値より平均順位が上で、20通り調整した LightGBM と統計的に区別できない精度が出ます（v0.7.0）。
学習時間は1回あたり中央値 1.35秒（各ライブラリとも既定のスレッド設定）で、CatBoost の既定値（2.6秒）より短く、LightGBM（0.33秒）や XGBoost（0.17秒）よりは長いです（v0.9.0）。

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
pip install ibu-boost            # CPU 版（numba）
pip install "ibu-boost[triton]"  # GPU 版（CUDA。Windows では triton-windows が入る）
```

## 使い方

```python
from ibu_boost import ScreeningBooster

model = ScreeningBooster()                      # 回帰。分類は objective="binary" / "multiclass"
model.fit(X_train, y_train)
pred = model.predict(X_test)          # 分類なら predict_proba()
print(model.mean_accept_rate())       # スクリーニングを通過した候補の割合
```

scikit-learn 形式のクラスもあります（v0.10.0）。`cross_val_score`、`GridSearchCV`、`Pipeline`、`clone` で
そのまま使え、sklearn の標準検査（`check_estimator`）をすべて通ります。pandas の DataFrame もそのまま渡せます。

```python
from ibu_boost import ScreeningClassifier, ScreeningRegressor

clf = ScreeningClassifier().fit(X_train, y_train)   # ラベルは文字列でも可、3クラス以上は softmax
proba = clf.predict_proba(X_test)                    # [n, クラス数]
reg = ScreeningRegressor().fit(df_train, y_train)    # DataFrame（文字列・カテゴリ列もそのまま）
reg.save("model.ibu")                                # 読み込みは ibu_boost.load("model.ibu")
```

**既定値（v0.7.0）**: 葉優先で葉63枚までの木を1000本、学習率 0.03、スクリーニング閾値 c=4、
James–Stein 縮小 k=4、行・列のサブサンプリング 0.8。35件のベンチマークの半分（開発用）だけで選び、
残り半分（評価用）で確かめた設定です。早期打ち切りなしで1000本育てても過学習しないのは、閾値のおかげです。
`tree_type="oblivious"` のときは v0.6 までの既定値（深さ6の depth-wise、c=2、縮小・サブサンプリングなし）になります。
`device="cuda"` で GPU（Triton）を使います。
`params="auto"` にすると、検証データ（`fit(X, y, eval_set=(X_val, y_val))`、
省略時は学習データの20%）を使って、ラウンドごとに閾値を学習します。

個別に変えられるパラメータ（`tree_type="non_oblivious"` のみ）:

- `growth="leafwise"`, `max_leaves=63`: LightGBM と同じ葉優先の成長（`"depthwise"` も可）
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

**調整なしの比較（評価用データ17件、v0.7.0）**

既定値の設定は開発用の18件だけで選び、この17件は選ぶあいだ一度も使っていません。

| SBT の既定値と比べた相手 | 勝ち / 負け | 差の平均 | Wilcoxon p |
|---|---|---|---|
| CatBoost 既定値 | 12 / 5 | +0.0017 | 0.19 |
| LightGBM 既定値 | 15 / 1 | +0.0052 | <0.001 |
| XGBoost 既定値 | 17 / 0 | +0.0138 | <0.001 |
| LightGBM を20設定で調整（検証データ5千件も使用） | 7 / 10 | −0.0047 | 0.21 |

平均順位（既定値の4モデル中）: **SBT 1.41**、CatBoost 2.06、LightGBM 2.76、XGBoost 3.76。
CatBoost に勝ったとまでは言えません（p=0.19）。1回の学習時間の中央値（v0.9.0）は、全ライブラリ1スレッドで SBT 2.1秒、CatBoost 6.5秒、
LightGBM 0.2秒、既定のスレッド設定で SBT 1.35秒、CatBoost 2.6秒、LightGBM 0.33秒、XGBoost 0.17秒です（v0.7.0 では SBT 43秒でした）。

**調整どうしの比較（35件、v0.6.0）**: ビン数も探索に含めると、SBT は LightGBM と統計的に区別できず（17勝12敗、p=0.68）、
XGBoost には勝ち越します（25勝8敗、p=0.02）。

詳細は [`REPORT_tabular.md`](benchmarks/REPORT_tabular.md) にあります。

## 機能

- **絶対閾値による分割の打ち切り**: ρ がすべて 0 なら、そのノードは葉になる
- **2種類の木**: 通常の木と、oblivious 木（CatBoost 型の対称木）
- **欠損値**: 欠損を左右どちらへ送るかを分割ごとに学習（XGBoost と同じ方式）
- **目的関数**: 回帰（MSE）、二値分類（log-loss）、多クラス分類（softmax。1ラウンドにクラスごとに1本）
- **scikit-learn 互換**: `ScreeningRegressor` / `ScreeningClassifier`。pandas の DataFrame 入力（数値・bool・欠損ありの整数/小数列）
- **カテゴリ変数**: DataFrame の文字列・カテゴリ列を自動で扱う（水準が少なければ整数コード、多ければ out-of-fold のターゲット統計量と頻度）。
  28件で LightGBM に25勝3敗、XGBoost に27勝1敗、CatBoost に16勝12敗（`benchmarks/REPORT_categorical.md`）。
  `categorical_pairs=True` でカテゴリ同士の組み合わせも作る（ID 的な列の交互作用が効くデータ向け。Amazon で AUC 0.788 → 0.810）
- **モデルの保存**: `model.save(path)` / `ibu_boost.load(path)`（pickle なので信頼できるファイルだけ読み込む）
- **サンプルの重み**: `fit(X, y, sample_weight=w)`。勾配とヘシアンに重みを掛ける（XGBoost / LightGBM と同じ）
- **特徴量重要度**: `feature_importances_`（スクリーニングにかけた標準化 gain の合計を正規化）、`feature_importance("split")`（分割回数）
- **診断**: `mean_accept_rate()` で、スクリーニングが効きすぎていないか・効いていないかを確認できる
- **`ScreeningParamSearch`**: `(s_w, s_r)` を K-fold のグリッドサーチで調整する
- **numba CPU カーネル**: ヒストグラム作成・分割探索・木の成長・予測をコンパイルして実行する（`IBU_BOOST_NO_NUMBA=1` で NumPy 版）。`n_jobs` でマルチスレッド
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
- **v0.8.0: numba による高速化。** 既定設定（葉優先）では木1本の成長をまるごと numba でコンパイルし、
  予測の木のたどりもコンパイルしました。評価用データ17件の学習時間の中央値は 43秒 → **3.8秒**
  （約11倍、Bioresponse は 689秒 → 63秒）で、17件中15件で CatBoost の既定値より速くなりました。
  分割探索を float32 から float64 にしたので予測は完全には一致しませんが、精度は変わりません
  （17件中7件で上、10件で下、差の平均 −0.00001、p=0.75）。
- **v0.9.0: さらに高速化とマルチスレッド。** 分割探索の無駄（空のビン、最小サンプル数を満たさない範囲、
  未使用の診断値の計算）を省き、サブサンプルのコピーや木ごとの Python オブジェクト作成をなくしました。
  1スレッドで中央値 3.8秒 → **2.1秒**、17件すべてで CatBoost の既定値より速くなりました。
  `n_jobs`（既定は自動で1・4・8スレッド）で特徴量をスレッドに分けて並列化します。スレッド数を変えても
  木はビット単位で同じです。既定のスレッド設定どうしでは SBT 1.35秒、CatBoost 2.6秒です。
  精度は v0.8.0 と区別できません（7件で上、10件で下、差の平均 −0.00017、p=0.13）。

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
