# Fruit-restriction component and experiment

Drop these folders into the PrutasAI repo (same relative paths).

## What is here
| Path | Purpose |
|---|---|
| `app/src/core/detection/detectionPolicy.ts` | Strategy + factory: `unrestricted` and `fruit_restricted` policies, using `CROP_DISEASE_MATRIX` |
| `app/src/core/detection/__tests__/detectionPolicy.test.ts` | Jest tests (33) |
| `ml/experiments/fruit_restriction/policies.py` | Same policies in Python, used by the experiment |
| `ml/experiments/fruit_restriction/metrics.py` | Matching, AP and P/R/F1, following the Ultralytics procedure |
| `ml/experiments/fruit_restriction/run_experiment.py` | Runs conditions A, B, C and writes raw data and results |
| `ml/experiments/fruit_restriction/tests/` | Pytest tests (27) |

## Run the tests
```
# app (from the repo root, after npm install)
npm --prefix app test -- detectionPolicy
# python
pip install pytest numpy
python -m pytest ml/experiments/fruit_restriction/tests -q
```

## Run the experiment (Colab, GPU)
The test images and labels are not in the repo, so use your dataset folders.
```
pip install ultralytics
python -m ml.experiments.fruit_restriction.run_experiment \
  --disease-weights <path>/disease_detector_v1/weights/best.pt \
  --fruit-weights   <path>/fruit_detector_v1/weights/best.pt \
  --images <dataset>/images/test --labels <dataset>/labels/test \
  --out results/fruit_restriction \
  --reference-metrics <path>/disease_detector_v1/test_metrics.json
```
Test image file names must start with `mango_` or `papaya_` (as in the fruit-match notebook).

Outputs in `--out`: `raw_predictions.json`, `results.json`, `summary.csv`, `per_class.csv`, `run_info.json`.
Check `crosscheck_A_vs_yolo_val` in `results.json` first: condition A should be close to the
mAP50 (0.619) and mAP50-95 (0.376) of the YOLO.val() run. If it is not, fix the evaluator before
reading any comparison.
