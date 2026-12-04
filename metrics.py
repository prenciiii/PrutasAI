"""Detection metrics that follow the Ultralytics validation procedure.

Matching rule (per image, per IoU threshold 0.50:0.05:0.95), AP interpolation
(101 points) and the rank-ordered greedy matching are ported from Ultralytics 8.4
(ultralytics.utils.metrics._match_iou, compute_ap, ap_per_class) so that condition A
can be cross-checked against the test_metrics.json produced by YOLO.val().
"""
from __future__ import annotations

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
_trapz = getattr(np, "trapezoid", None) or np.trapz


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix (len(a), len(b)) for boxes in xyxy format."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-16)


def match_predictions(pred_cls, true_cls, iou) -> np.ndarray:
    """Boolean (n_pred, 10) matrix: is each prediction a true positive at each IoU.

    Predictions must be ordered by descending confidence. Each prediction, in rank
    order, takes the best still-unmatched ground truth of its class (COCO-style
    greedy matching, as in Ultralytics 8.4 ``_match_iou``).
    """
    pred_cls = np.asarray(pred_cls)
    true_cls = np.asarray(true_cls)
    n_pred = len(pred_cls)
    result = np.zeros((n_pred, len(IOU_THRESHOLDS)), dtype=bool)
    if n_pred == 0 or len(true_cls) == 0:
        return result
    iou = np.asarray(iou) * (true_cls[:, None] == pred_cls[None, :])
    matched = np.zeros((iou.shape[0], len(IOU_THRESHOLDS)), dtype=bool)
    cols = np.arange(len(IOU_THRESHOLDS))
    for j in np.flatnonzero((iou >= IOU_THRESHOLDS.min()).any(0)):
        available = np.where(matched, 0, iou[:, j, None])
        k = available.argmax(0)
        hits = available[k, cols] >= IOU_THRESHOLDS
        result[j] = hits
        matched[k, cols] |= hits
    return result


_AP_X = np.linspace(0, 1, 101)  # COCO recall thresholds


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style AP at 101 recall thresholds (as in Ultralytics 8.4)."""
    recall = np.asarray(recall, dtype=float)
    mpre = np.concatenate(([1.0], np.asarray(precision, dtype=float), [0.0], [0.0]))
    np.maximum.accumulate(mpre[::-1], out=mpre[::-1])
    return float(mpre[1 + np.searchsorted(recall, _AP_X)].mean())


def average_precision(tp, conf, pred_cls, target_cls, n_classes):
    """AP per class and IoU threshold -> array (n_classes, 10); NaN if no ground truth."""
    tp = np.asarray(tp).reshape(-1, len(IOU_THRESHOLDS))
    conf = np.asarray(conf, dtype=float)
    pred_cls = np.asarray(pred_cls)
    target_cls = np.asarray(target_cls)
    ap = np.full((n_classes, len(IOU_THRESHOLDS)), np.nan)
    for c in range(n_classes):
        n_gt = int((target_cls == c).sum())
        if n_gt == 0:
            continue
        idx = np.flatnonzero(pred_cls == c)
        if idx.size == 0:
            ap[c] = 0.0
            continue
        idx = idx[np.argsort(-conf[idx], kind="stable")]
        for j in range(len(IOU_THRESHOLDS)):
            correct = tp[idx, j]
            if j == 0:
                ranks = np.arange(1, correct.size + 1)
                tpc = correct.cumsum()
            else:
                ranks = np.flatnonzero(correct) + 1
                tpc = np.arange(1, ranks.size + 1)
            ap[c, j] = compute_ap(tpc / n_gt, tpc / ranks)
    return ap


def per_image_match(pred, gt):
    """pred: list of (cls, conf, xyxy); gt: list of (cls, xyxy). Returns tp matrix."""
    if not pred:
        return np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
    p_cls = [p[0] for p in pred]
    p_box = [p[2] for p in pred]
    g_cls = [g[0] for g in gt]
    g_box = [g[1] for g in gt]
    iou = box_iou(g_box, p_box) if gt else np.zeros((0, len(pred)))
    return match_predictions(p_cls, g_cls, iou)


def evaluate(preds_by_image, gts_by_image, n_classes, conf_pr=0.25):
    """Evaluate predictions for a set of images.

    preds_by_image / gts_by_image: dicts keyed by image id. Predictions must hold
    every detection down to a very low confidence (mAP); precision, recall and F1
    are computed from the detections with conf >= conf_pr at IoU 0.50.
    """
    ids = sorted(gts_by_image)
    # matching is rank based, so every image's detections are ordered by confidence
    preds_by_image = {k: sorted(v, key=lambda p: -p[1]) for k, v in preds_by_image.items()}
    all_tp, all_conf, all_pcls, all_tcls = [], [], [], []
    tp_img = np.zeros((len(ids), n_classes))
    fp_img = np.zeros((len(ids), n_classes))
    gt_img = np.zeros((len(ids), n_classes))
    for k, i in enumerate(ids):
        pred = preds_by_image.get(i, [])
        gt = gts_by_image[i]
        tp = per_image_match(pred, gt)
        for g in gt:
            gt_img[k, g[0]] += 1
        all_tcls += [g[0] for g in gt]
        if pred:
            all_tp.append(tp)
            all_conf += [p[1] for p in pred]
            all_pcls += [p[0] for p in pred]
            for t, p in zip(tp[:, 0], pred):
                if p[1] >= conf_pr:
                    (tp_img if t else fp_img)[k, p[0]] += 1
    tp_all = np.concatenate(all_tp) if all_tp else np.zeros((0, 10), dtype=bool)
    ap = average_precision(tp_all, all_conf, all_pcls, all_tcls, n_classes)
    out = summarize_counts(tp_img.sum(0), fp_img.sum(0), gt_img.sum(0))
    out.update({
        "map50": float(np.nanmean(ap[:, 0])),
        "map50_95": float(np.nanmean(ap)),
        "ap50_per_class": ap[:, 0].tolist(),
        "ap50_95_per_class": np.nanmean(ap, axis=1).tolist(),
        "n_images": len(ids),
        "counts": {"tp": tp_img, "fp": fp_img, "gt": gt_img, "ids": ids},
    })
    return out


def summarize_counts(tp, fp, gt):
    """Macro (mean over classes with ground truth) and micro P/R/F1 from counts."""
    tp, fp, gt = (np.asarray(x, dtype=float) for x in (tp, fp, gt))
    has = gt > 0
    p_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r_c = np.divide(tp, gt, out=np.zeros_like(tp), where=has)
    f_c = np.divide(2 * p_c * r_c, p_c + r_c, out=np.zeros_like(tp), where=(p_c + r_c) > 0)
    p_mi = tp.sum() / (tp.sum() + fp.sum()) if (tp.sum() + fp.sum()) > 0 else 0.0
    r_mi = tp.sum() / gt.sum() if gt.sum() > 0 else 0.0
    f_mi = 2 * p_mi * r_mi / (p_mi + r_mi) if (p_mi + r_mi) > 0 else 0.0
    return {
        "precision_macro": float(p_c[has].mean()), "recall_macro": float(r_c[has].mean()),
        "f1_macro": float(f_c[has].mean()),
        "precision_micro": float(p_mi), "recall_micro": float(r_mi), "f1_micro": float(f_mi),
        "precision_per_class": p_c.tolist(), "recall_per_class": r_c.tolist(),
        "f1_per_class": f_c.tolist(),
    }
