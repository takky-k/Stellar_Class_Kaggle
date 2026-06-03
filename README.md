# Stellar Class Clean Project

Kaggle の stellar class 予測用プロジェクトです。
EDA のコードは `src/stellar_phase4_pipeline.py` から削除済みです。既に作成された `outputs/reports/eda/` などの結果ファイルは残しています。

## フォルダ構成

```text
stellar-class-clean/
├─ data/
│  ├─ train.csv
│  ├─ test.csv
│  └─ sample_submission.csv
├─ src/
│  └─ stellar_phase4_pipeline.py
├─ outputs/
├─ requirements.txt
├─ run_debug.ps1
└─ run_full.ps1
```

## 自分のPCで実行する手順

PowerShell でこのフォルダに移動します。

```powershell
cd C:\Projects\stellar-class-clean
```

仮想環境を作ります。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

もし Activate.ps1 が止まる場合は、そのPowerShellだけ実行ポリシーを緩めてから有効化します。

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

ライブラリを入れます。

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

まず軽い確認をします。

```powershell
.\run_debug.ps1
```

問題なければ本番実行します。

```powershell
.\run_full.ps1
```

## 今回の修正内容

- EDA 実行部分と EDA 用の引数を `src/stellar_phase4_pipeline.py` から削除しました。
- LightGBM に `object` / `str` 型の特徴量が渡って落ちる問題を修正しました。
- 保存済みの `outputs/processed/feature_metadata.json` で `cat_cols` が空でも、読み込み時にカテゴリ列を再検出して補正します。
- LightGBM はカテゴリ列を `category` dtype に変換し、それ以外は数値化してから学習します。
- CatBoost / XGBoost 側も同じカテゴリ再検出に合わせて安全化しました。

## 出力

主な結果は次に保存されます。

```text
outputs/logs/
outputs/metrics/
outputs/oof/
outputs/test_preds/
outputs/submissions/
outputs/feature_importance/
```
