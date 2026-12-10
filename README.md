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
raw_gain  = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)
norm_gain = raw_gain / H                 # ノードの大きさに依存しないよう正規化
s         = 1 − exp(−norm_gain / τ)      # [0, 1) に収める
ρ         = max(1 − r·(1−s), 0)²         # Trim-and-Square。max(ρ)=0 なら分割しない
```

`τ = exp(s_w) + ε`、`r = exp(s_r) + 1`。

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
`params=ScreeningParams(s_w=-2.0, s_r=-6.0, lam=1.0)`。

## ベンチマーク

条件はすべて共通で、`n_estimators=100, max_depth=6, lr=0.1, λ=1, min_samples_leaf=20`。
80/20 分割で 3 seed の平均を取っています。

| データセット | 指標 | SBT（通常の木） | SBT（oblivious） | LightGBM | XGBoost |
|---|---|---|---|---|---|
| Adult（N=48,842） | AUC | **0.9249** | 0.9177 | 0.9281 | 0.9251 |
| Titanic（N=1,309） | AUC | 0.8688 | 0.8718 | 0.8689 | 0.8704 |
| California Housing（N=20,640） | RMSE | 0.4832 | — | 0.4711 | 0.4713 |

分類では XGBoost と同程度、回帰では LightGBM より約2.6%悪い結果です。

**GPU（RTX 4060 Ti、California Housing、oblivious）**

| | CPU（NumPy） | GPU（Triton） | 倍率 |
|---|---|---|---|
| 学習全体 | 2.62 s | 1.67 s | 1.57× |
| カーネル単体（N=65536, F=8） | 17.6 ms | 0.58 ms | 30× |

CPU と GPU の予測結果は一致します（`tests/test_triton_consistency.py` で確認）。
学習全体の倍率がカーネル単体より小さいのは、サンプルの振り分けや葉の値の計算が
まだ CPU 側の Python で動いているためです。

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

詳細は [`benchmarks/`](benchmarks/) 内の各 REPORT と [English README](README.en.md) を参照してください。

## 未解決の課題

1. **スクリーニングは普通の argmax-gain より役に立つのか。** スクリーニングは数学的には
   「ゲイン最大の分割を選び、正規化ゲインが閾値 `t = τ·ln(r)` 未満なら分割しない」と
   同じ操作です（`(s_w, s_r)` は t を通してしか効きません。`tests/test_screening_threshold.py` で確認）。
   勾配をノード内で標準化しているので、t は「ノード内の勾配の分散のうち、その分割で説明できる割合」の
   下限にあたり、LightGBM の `min_gain_to_split`（絶対値）とは性質が違います。
   現在の初期設定 `s_r=-6`（t≈3.4e-4）ではほとんど何も弾きません。
   **検証結果**（[`REPORT_screening_value.md`](benchmarks/REPORT_screening_value.md)）:
   - 小さくノイズの多いデータでは、t を調整すると `min_gain_to_split` と同程度に改善しました
   - 一方、t を一定にすると、大きなデータでは厳しすぎて精度が落ちました
   - 本物の分割と見分けるのに必要な割合は 1/n に比例して小さくなるので、割合の閾値が N に依存しない設計は統計的に逆向きでした

   次は、ノードのサンプル数に応じて閾値が変わる形（標準化した勾配で raw_gain > c、χ² 検定に相当）を試します。
2. **大規模データでの検証。** Higgs（1,100万件）などではまだ試していません。
3. **`(s_w, s_r)` を学習で決める。** 勾配 `∂ρ/∂s_w`, `∂ρ/∂s_r` は
   `screening_split.py` に実装済みで、まだ使われていません。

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
