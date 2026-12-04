# PrutasAI: Fruit-Restriction Study (SE2 Final Project)

This repository is a fork of [christianrambernales/PrutasAI](https://github.com/christianrambernales/PrutasAI), the thesis app of our group (De La Salle University - Dasmariñas, College of Information and Computer Studies). It was made for the Software Engineering 2 final project, Option B: algorithms and intelligent features.

## Purpose

The project tests thesis hypothesis 4: whether limiting the YOLOv11n detector's output to the diseases that are valid for the selected fruit (mango, banana, or papaya) raises detection precision compared with unrestricted detection.

Three conditions are compared on the same test images and the same trained weights:

| Condition | Description |
|---|---|
| A. Unrestricted | The detector output is used as it is (baseline). |
| B. Restricted by true fruit | Detections of classes not allowed for the fruit are removed. |
| C. Restricted by classifier | Same as B, but the fruit comes from the fruit-match classifier. |

## What this fork adds

- `ml/experiments/fruit_restriction/`: the two detection policies, the metric code, the experiment runner, and its tests (Python).
- `app/src/core/detection/`: the same policies in TypeScript with Jest tests (optional).

## What this fork does not change

The original app code, including `cropMatrix.ts` and `scanStateMachine.ts`, is not edited. The policy is designed to sit between the detector output and the scan state machine.

## How to run

Run the tests:

```bash
pip install pytest numpy
python -m pytest ml/experiments/fruit_restriction/tests -q
```

Run the experiment (Google Colab with a GPU):

```bash
pip install ultralytics
python -m ml.experiments.fruit_restriction.run_experiment \
  --disease-weights <path>/disease_detector_v1/weights/best.pt \
  --fruit-weights <path>/fruit_detector_v1/weights/best.pt \
  --images <dataset>/images/test \
  --labels <dataset>/labels/test \
  --out results/fruit_restriction \
  --reference-metrics <path>/disease_detector_v1/test_metrics.json
```

Test image file names must start with `mango_` or `papaya_`.

## Results

Raw predictions and results are saved in `results/fruit_restriction/` after the experiment is run.

## Credit

The original repository belongs to its owner, and it is used here only as the reference system. Authors of this fork: Justin Gie E. Santander, Christian Ram O. Bernales, Prince Peter T. Osorio.
