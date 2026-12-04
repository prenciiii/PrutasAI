"""Experiment: unrestricted vs fruit-restricted detection on the PrutasAI test split.

Conditions (same detector weights, same test images):
  A  unrestricted                       (baseline)
  B  restricted by the true fruit       (user always selects the correct fruit)
  C  restricted by the classifier fruit (fruit-match classifier decides; images
                                         under the confidence gate are rejected)

Usage (Colab, T4, after `pip install ultralytics`):
  python -m ml.experiments.fruit_restriction.run_experiment \
      --disease-weights /content/drive/MyDrive/PrutasAI_runs/disease_detector_v1/weights/best.pt \
      --fruit-weights   /content/drive/MyDrive/PrutasAI_runs/fruit_detector_v1/weights/best.pt \
      --images /content/dataset/images/test --labels /content/dataset/labels/test \
      --out results/fruit_restriction --reference-metrics disease_detector_v1/test_metrics.json

Nothing in this script contains result values: every number is computed from the
weights and test images that are passed in, and raw predictions are saved.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from .metrics import evaluate, summarize_counts
from .policies import CLASS_NAMES, Detection, create_policy

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRUITS = ("mango", "papaya", "banana")
N_CLASSES = len(CLASS_NAMES)


def fruit_from_filename(name: str):
    """Fruit named by the file prefix (mango_..., papaya_..., banana_...), else None."""
    low = name.lower()
    for fruit in FRUITS:
        if low.startswith(fruit + "_"):
            return fruit
    return None


def read_yolo_labels(path: Path, width: int, height: int):
    """YOLO txt (cls xc yc w h, normalized) -> [(cls, (x1, y1, x2, y2))] in pixels."""
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, xc, yc, w, h = int(parts[0]), *map(float, parts[1:5])
        boxes.append((c, ((xc - w / 2) * width, (yc - h / 2) * height,
                          (xc + w / 2) * width, (yc + h / 2) * height)))
    return boxes


def to_detections(rows):
    return [Detection(int(r[0]), float(r[1]), tuple(float(v) for v in r[2:6])) for r in rows]


def to_eval_format(dets):
    return [(d.cls, d.conf, d.box) for d in dets]


def apply_conditions(raw, fruit_true, classifier, fruit_gate):
    """Return {condition: {image: [Detection]}} and the list of rejected images (C)."""
    unrestricted = create_policy("unrestricted")
    restricted = create_policy("fruit_restricted")
    out = {"A": {}, "B": {}, "C": {}}
    rejected = []
    for name, dets in raw.items():
        out["A"][name] = list(unrestricted.apply(dets, fruit_true[name]).kept)
        out["B"][name] = list(restricted.apply(dets, fruit_true[name]).kept)
        pred_fruit, pred_conf = classifier[name]
        if pred_conf < fruit_gate or pred_fruit not in ("mango", "papaya", "banana"):
            out["C"][name] = []
            rejected.append(name)
        else:
            out["C"][name] = list(restricted.apply(dets, pred_fruit).kept)
    return out, rejected


def bootstrap_difference(base, other, n_boot=1000, seed=42):
    """95% bootstrap interval (resampling images) of other - base for P and R."""
    rng = np.random.default_rng(seed)
    n = base["tp"].shape[0]
    res = {k: [] for k in ("precision_macro", "recall_macro", "precision_micro", "recall_micro")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sb = summarize_counts(base["tp"][idx].sum(0), base["fp"][idx].sum(0), base["gt"][idx].sum(0))
        so = summarize_counts(other["tp"][idx].sum(0), other["fp"][idx].sum(0), other["gt"][idx].sum(0))
        for k in res:
            res[k].append(so[k] - sb[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in res.items()}


def time_policy(detections_by_image, fruit_by_image, policy_name, repeats=20):
    """Per-image time (ms) of policy.apply, in-process, excluding model inference."""
    policy = create_policy(policy_name)
    samples = []
    for name, dets in detections_by_image.items():
        fruit = fruit_by_image[name]
        t0 = time.perf_counter()
        for _ in range(repeats):
            policy.apply(dets, fruit)
        samples.append((time.perf_counter() - t0) / repeats * 1000)
    samples.sort()
    return {"mean_ms": statistics.fmean(samples), "median_ms": statistics.median(samples),
            "p95_ms": samples[int(0.95 * (len(samples) - 1))], "max_ms": samples[-1]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def strip_counts(res):
    return {k: v for k, v in res.items() if k != "counts"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--disease-weights", required=True)
    ap.add_argument("--fruit-weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf-pr", type=float, default=0.25, help="operating point for P/R/F1")
    ap.add_argument("--conf-map", type=float, default=0.001, help="confidence floor for mAP")
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fruit-gate", type=float, default=0.85,
                    help="FRUIT_CONFIDENCE_THRESHOLD of app/src/core/config/cropMatrix.ts")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--reference-metrics", default=None,
                    help="test_metrics.json from YOLO.val(), used only to cross-check condition A")
    ap.add_argument("--device", default=0)
    args = ap.parse_args()

    import ultralytics
    import torch
    from PIL import Image
    from ultralytics import YOLO
    from ultralytics.utils import nms as _nms

    # YOLO.val() uses multi-label NMS; predict() does not. Use the same NMS as val()
    # so that condition A is comparable with the original test_metrics.json.
    _orig_nms = _nms.non_max_suppression

    def _multi_label_nms(*a, **k):
        k["multi_label"] = True
        return _orig_nms(*a, **k)

    _nms.non_max_suppression = _multi_label_nms

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    skipped = [p.name for p in images if fruit_from_filename(p.name) is None]
    images = [p for p in images if fruit_from_filename(p.name) is not None]
    print(f"{len(images)} test images, {len(skipped)} skipped (no fruit prefix)")

    detector = YOLO(args.disease_weights)
    classifier = YOLO(args.fruit_weights)

    raw, gts, fruit_true, clf = {}, {}, {}, {}
    size_mismatch = []
    for p in images:
        fruit_true[p.name] = fruit_from_filename(p.name)
        r = detector.predict(str(p), conf=args.conf_map, iou=args.nms_iou, imgsz=args.imgsz,
                             max_det=300, verbose=False, device=args.device)[0]
        h, w = r.orig_shape[:2]
        if (w, h) != Image.open(p).size:
            size_mismatch.append(p.name)
        gts[p.name] = read_yolo_labels(Path(args.labels) / (p.stem + ".txt"), w, h)
        raw[p.name] = [Detection(int(c), float(s), tuple(map(float, b)))
                       for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy())]
        rc = classifier.predict(str(p), imgsz=224, verbose=False, device=args.device)[0]
        clf[p.name] = (rc.names[int(rc.probs.top1)], float(rc.probs.top1conf))

    (out / "raw_predictions.json").write_text(json.dumps(
        {n: {"fruit_true": fruit_true[n], "fruit_pred": clf[n][0], "fruit_pred_conf": clf[n][1],
             "dets": [[d.cls, d.conf, *d.box] for d in dets]} for n, dets in raw.items()}))

    conditions, rejected = apply_conditions(raw, fruit_true, clf, args.fruit_gate)
    gt_eval = {n: gts[n] for n in raw}

    results, counts = {}, {}
    for cond, per_image in conditions.items():
        preds = {n: to_eval_format(d) for n, d in per_image.items()}
        res = evaluate(preds, gt_eval, N_CLASSES, args.conf_pr)
        counts[cond] = res["counts"]
        results[cond] = {"overall": strip_counts(res), "per_fruit": {}}
        for fruit in sorted(set(fruit_true.values())):
            ids = {n for n in raw if fruit_true[n] == fruit}
            sub = evaluate({n: preds[n] for n in ids}, {n: gt_eval[n] for n in ids},
                           N_CLASSES, args.conf_pr)
            results[cond]["per_fruit"][fruit] = strip_counts(sub)

    difference = {c: bootstrap_difference(counts["A"], counts[c], args.n_boot) for c in ("B", "C")}
    timing = {name: time_policy(raw, fruit_true, name) for name in ("unrestricted", "fruit_restricted")}

    removed_total = sum(len(raw[n]) - len(conditions["B"][n]) for n in raw)
    classifier_errors = [n for n in raw if clf[n][0] != fruit_true[n]]
    summary = {
        "class_names": list(CLASS_NAMES),
        "n_images": len(raw), "images_per_fruit": {f: sum(1 for v in fruit_true.values() if v == f)
                                                   for f in set(fruit_true.values())},
        "operating_point": {"conf_pr": args.conf_pr, "iou_match": 0.5, "conf_map": args.conf_map,
                            "nms_iou": args.nms_iou},
        "results": results, "difference_vs_A_95ci": difference, "policy_timing_ms": timing,
        "detections_removed_by_B_at_conf_floor": removed_total,
        "classifier_errors": classifier_errors,
        "classifier_rejected_by_gate": rejected,
    }
    if args.reference_metrics:
        ref = json.loads(Path(args.reference_metrics).read_text())
        a = results["A"]["overall"]
        summary["crosscheck_A_vs_yolo_val"] = {
            "map50_ours": a["map50"], "map50_val": ref["mAP50"],
            "map50_95_ours": a["map50_95"], "map50_95_val": ref["mAP50-95"],
            "note": "same weights and split; small differences come from predict() vs val() "
                    "preprocessing. A large gap means the evaluator must be fixed before use."}
    summary["images_with_exif_size_mismatch"] = len(size_mismatch)
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    print("images whose size differs between PIL and the model:", len(size_mismatch))
    if args.reference_metrics:
        c = summary["crosscheck_A_vs_yolo_val"]
        print("CROSSCHECK mAP50 ours", round(c["map50_ours"], 4), "vs val", round(c["map50_val"], 4),
              "-> OK" if abs(c["map50_ours"] - c["map50_val"]) <= 0.03 else "-> WARNING: do not use these results")

    with open(out / "summary.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["condition", "scope", "precision_macro", "recall_macro", "f1_macro",
                     "precision_micro", "recall_micro", "map50", "map50_95"])
        for cond, r in results.items():
            for scope, m in [("all", r["overall"]), *r["per_fruit"].items()]:
                wr.writerow([cond, scope] + [round(m[k], 4) for k in (
                    "precision_macro", "recall_macro", "f1_macro", "precision_micro",
                    "recall_micro", "map50", "map50_95")])
    with open(out / "per_class.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["condition", "class", "precision", "recall", "f1", "ap50", "ap50_95"])
        for cond, r in results.items():
            o = r["overall"]
            for i, name in enumerate(CLASS_NAMES):
                wr.writerow([cond, name] + [round(float(o[k][i]), 4) for k in (
                    "precision_per_class", "recall_per_class", "f1_per_class",
                    "ap50_per_class", "ap50_95_per_class")])
    (out / "run_info.json").write_text(json.dumps({
        "python": platform.python_version(), "ultralytics": ultralytics.__version__,
        "torch": torch.__version__, "numpy": np.__version__,
        "disease_weights_sha256": sha256(Path(args.disease_weights)),
        "fruit_weights_sha256": sha256(Path(args.fruit_weights)),
        "args": vars(args), "skipped_files": skipped, "image_list": sorted(raw)}, indent=2))
    print(json.dumps({c: {k: round(results[c]["overall"][k], 4) for k in (
        "precision_macro", "recall_macro", "f1_macro", "map50", "map50_95")} for c in results}, indent=2))
    print("difference vs A (95% bootstrap CI):", json.dumps(difference, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    main()
