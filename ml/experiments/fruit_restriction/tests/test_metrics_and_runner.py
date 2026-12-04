import numpy as np
import pytest

from ml.experiments.fruit_restriction.metrics import (
    box_iou, compute_ap, evaluate, match_predictions, summarize_counts)
from ml.experiments.fruit_restriction.policies import Detection
from ml.experiments.fruit_restriction.run_experiment import (
    apply_conditions, bootstrap_difference, fruit_from_filename, read_yolo_labels,
    time_policy)


def test_box_iou_identical_disjoint_and_half():
    a = [[0, 0, 10, 10]]
    assert box_iou(a, a)[0, 0] == pytest.approx(1.0)
    assert box_iou(a, [[20, 20, 30, 30]])[0, 0] == 0.0
    assert box_iou(a, [[0, 0, 10, 5]])[0, 0] == pytest.approx(0.5)


def test_match_requires_same_class_and_is_one_to_one():
    iou = np.array([[0.9, 0.8]])  # one ground truth, two predictions
    tp = match_predictions([1, 1], [1], iou)
    assert tp[:, 0].sum() == 1  # only one prediction may claim the box
    assert not match_predictions([2], [1], np.array([[0.9]])).any()


def test_perfect_predictions_give_ap_of_one():
    assert compute_ap(np.array([1.0]), np.array([1.0])) == pytest.approx(1.0, abs=1e-6)


def test_matching_is_by_confidence_rank_not_by_best_iou():
    # prediction 0 (highest confidence) has IoU 0.6, prediction 1 has IoU 0.9
    iou = np.array([[0.6, 0.9]])
    tp = match_predictions([0, 0], [0], iou)
    assert tp[0, 0] and not tp[1, 0]          # rank 0 claims the box at IoU 0.5
    assert not tp[0, 5] and tp[1, 5]          # at IoU 0.75 rank 0 misses, rank 1 hits


def test_evaluate_perfect_and_empty():
    gts = {"a": [(0, (0, 0, 10, 10))], "b": [(1, (0, 0, 10, 10))]}
    perfect = {"a": [(0, 0.9, (0, 0, 10, 10))], "b": [(1, 0.9, (0, 0, 10, 10))]}
    r = evaluate(perfect, gts, 3, 0.25)
    assert r["map50"] == pytest.approx(1.0, abs=1e-6)
    assert r["precision_macro"] == 1.0 and r["recall_macro"] == 1.0
    r0 = evaluate({}, gts, 3, 0.25)
    assert r0["map50"] == 0.0 and r0["recall_macro"] == 0.0


def test_false_positive_lowers_precision_not_recall():
    gts = {"a": [(0, (0, 0, 10, 10))]}
    preds = {"a": [(0, 0.9, (0, 0, 10, 10)), (1, 0.8, (50, 50, 60, 60))]}
    r = evaluate(preds, gts, 3, 0.25)
    assert r["precision_micro"] == pytest.approx(0.5)
    assert r["recall_micro"] == 1.0


def test_confidence_floor_for_precision_and_recall():
    gts = {"a": [(0, (0, 0, 10, 10))]}
    preds = {"a": [(0, 0.2, (0, 0, 10, 10))]}  # below 0.25 -> not counted at the operating point
    r = evaluate(preds, gts, 3, 0.25)
    assert r["recall_micro"] == 0.0 and r["map50"] > 0.9  # but still counts for mAP


def test_summarize_counts_macro_ignores_classes_without_ground_truth():
    s = summarize_counts([1, 0], [0, 0], [1, 0])
    assert s["recall_macro"] == 1.0 and s["precision_macro"] == 1.0


def test_fruit_from_filename():
    assert fruit_from_filename("Mango_001.jpg") == "mango"
    assert fruit_from_filename("papaya_x.png") == "papaya"
    assert fruit_from_filename("random.jpg") is None


def test_read_yolo_labels(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("2 0.5 0.5 0.2 0.4\n\n")
    (cls, box), = read_yolo_labels(f, 100, 200)
    assert cls == 2
    assert box == pytest.approx((40, 60, 60, 140))
    assert read_yolo_labels(tmp_path / "missing.txt", 100, 100) == []


def make_raw():
    # class ids: 1 Black Spot (papaya only), 4 Scab (mango only), 0 Anthracnose (all)
    return {"mango_1.jpg": [Detection(1, 0.9, (0, 0, 5, 5)), Detection(0, 0.8, (0, 0, 5, 5))],
            "papaya_1.jpg": [Detection(4, 0.9, (0, 0, 5, 5)), Detection(0, 0.7, (0, 0, 5, 5))]}


def test_apply_conditions_a_b_c():
    raw = make_raw()
    truth = {"mango_1.jpg": "mango", "papaya_1.jpg": "papaya"}
    clf = {"mango_1.jpg": ("mango", 0.99), "papaya_1.jpg": ("mango", 0.95)}  # one wrong
    out, rejected = apply_conditions(raw, truth, clf, 0.85)
    assert len(out["A"]["mango_1.jpg"]) == 2
    assert [d.cls for d in out["B"]["mango_1.jpg"]] == [0]
    assert [d.cls for d in out["B"]["papaya_1.jpg"]] == [0]
    # C follows the classifier: the papaya image is treated as mango, so Scab survives
    assert [d.cls for d in out["C"]["papaya_1.jpg"]] == [4, 0]
    assert rejected == []


def test_low_confidence_fruit_is_rejected_in_condition_c():
    raw = make_raw()
    truth = {"mango_1.jpg": "mango", "papaya_1.jpg": "papaya"}
    clf = {"mango_1.jpg": ("mango", 0.5), "papaya_1.jpg": ("papaya", 0.99)}
    out, rejected = apply_conditions(raw, truth, clf, 0.85)
    assert out["C"]["mango_1.jpg"] == [] and rejected == ["mango_1.jpg"]


def test_bootstrap_is_reproducible_and_zero_for_identical_conditions():
    c = {"tp": np.array([[1, 0], [0, 1], [1, 1]], float),
         "fp": np.array([[0, 1], [1, 0], [0, 0]], float),
         "gt": np.array([[1, 1], [1, 1], [1, 1]], float)}
    d1 = bootstrap_difference(c, c, 50, seed=1)
    d2 = bootstrap_difference(c, c, 50, seed=1)
    assert d1 == d2
    assert all(lo == 0 and hi == 0 for lo, hi in d1.values())


def test_time_policy_reports_positive_times():
    raw = make_raw()
    t = time_policy(raw, {"mango_1.jpg": "mango", "papaya_1.jpg": "papaya"}, "fruit_restricted", 5)
    assert t["mean_ms"] >= 0 and t["max_ms"] >= t["median_ms"]
