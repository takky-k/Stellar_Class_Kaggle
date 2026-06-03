# Full production run: 10-fold, LightGBM + CatBoost + XGBoost
# Run this from the project root: stellar-class-clean

python src/stellar_phase4_pipeline.py `
  --data-dir data `
  --output-dir outputs `
  --n-folds 10 `
  --models lgbm cat xgb
