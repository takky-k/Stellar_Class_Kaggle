# Debug run: small data, quick check
# Run this first to confirm the environment works.

python src/stellar_phase4_pipeline.py `
  --data-dir data `
  --output-dir outputs_debug `
  --n-folds 3 `
  --models lgbm `
  --max-rows-debug 50000 `
  --lgbm-estimators 1000
