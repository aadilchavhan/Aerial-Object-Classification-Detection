"""
Authoritative YOLO evaluation module with IoU-based greedy matching.
Single source of truth for TP/FP/FN computation.

Usage:
    from src.yolo_eval import evaluate_split, greedy_match, compute_iou

    results = evaluate_split(model, "valid", conf=0.25, iou_thresh=0.5)
    # returns dict with 'overall' and per-class TP/FP/FN/precision/recall/F1
"""

import json
from pathlib import Path
import numpy as np
from ultralytics import YOLO
from tqdm import tqdm

# Project paths
ROOT = Path(__file__).parent.parent
DETECTION_DATA_DIR = ROOT / "object_detection_Dataset"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

CLASS_NAMES = ['Bird', 'drone']
CLASS_ID_TO_NAME = {0: 'Bird', 1: 'drone'}

DEFAULT_CONF_THRESHOLDS = [0.15, 0.25, 0.35, 0.50, 0.65]
DEFAULT_IOU_THRESH = 0.5


def compute_iou(box1, box2):
    """
    Compute IoU between two boxes in normalized xywh format (0-1).

    Args:
        box1: [x_center, y_center, width, height] normalized
        box2: [x_center, y_center, width, height] normalized

    Returns:
        IoU value in [0, 1]
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Convert to xyxy
    x1_min, y1_min = x1 - w1/2, y1 - h1/2
    x1_max, y1_max = x1 + w1/2, y1 + h1/2
    x2_min, y2_min = x2 - w2/2, y2 - h2/2
    x2_max, y2_max = x2 + w2/2, y2 + h2/2

    # Intersection
    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    if inter_xmax <= inter_xmin or inter_ymax <= inter_ymin:
        return 0.0

    inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter_area

    return inter_area / union


def load_gt_boxes(label_dir, img_name):
    """
    Load ground truth boxes from label file.

    Returns:
        boxes: list of [x, y, w, h] normalized
        classes: list of class indices (0=Bird, 1=drone)
    """
    label_path = label_dir / (Path(img_name).stem + ".txt")
    if not label_path.exists():
        return [], []

    boxes = []
    classes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])
                boxes.append([x, y, w, h])
                classes.append(cls)
    return boxes, classes


def greedy_match(pred_boxes, pred_classes, pred_confs, gt_boxes, gt_classes, iou_thresh=0.5):
    """
    Greedy matching: sort predictions by confidence descending,
    match each to best IoU GT of same class above threshold.

    Args:
        pred_boxes: list of [x, y, w, h] normalized
        pred_classes: list of class indices
        pred_confs: list of confidence scores
        gt_boxes: list of [x, y, w, h] normalized
        gt_classes: list of class indices
        iou_thresh: IoU threshold for match (default 0.5)

    Returns:
        tp_indices: list of prediction indices that are TP
        fp_indices: list of prediction indices that are FP
        fn_indices: list of GT indices that are FN (unmatched)
    """
    n_pred = len(pred_boxes)
    n_gt = len(gt_boxes)

    if n_pred == 0 or n_gt == 0:
        return [], [], list(range(n_gt))

    # Sort predictions by confidence descending
    pred_order = np.argsort(pred_confs)[::-1]

    gt_matched = [False] * n_gt
    tp_indices = []
    fp_indices = []

    for pi in pred_order:
        pred_box = pred_boxes[pi]
        pred_cls = pred_classes[pi]
        best_iou = 0
        best_gt_idx = -1

        for gi in range(n_gt):
            if gt_matched[gi]:
                continue
            if gt_classes[gi] != pred_cls:
                continue
            iou_val = compute_iou(pred_box, gt_boxes[gi])
            if iou_val > best_iou:
                best_iou = iou_val
                best_gt_idx = gi

        if best_iou >= iou_thresh:
            tp_indices.append(pi)
            gt_matched[best_gt_idx] = True
        else:
            fp_indices.append(pi)

    fn_indices = [gi for gi, m in enumerate(gt_matched) if not m]

    return tp_indices, fp_indices, fn_indices


def evaluate_split(model, split, conf_thresh, iou_thresh=DEFAULT_IOU_THRESH):
    """
    Evaluate model on a split (train/valid/test) at given confidence threshold.

    Args:
        model: YOLO model
        split: "train", "valid", or "test"
        conf_thresh: confidence threshold
        iou_thresh: IoU threshold for matching

    Returns:
        dict with 'overall' and per-class metrics (tp, fp, fn, precision, recall, f1, gt_total)
    """
    img_dir = DETECTION_DATA_DIR / split / "images"
    label_dir = DETECTION_DATA_DIR / split / "labels"

    img_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))

    total_tp = {0: 0, 1: 0}
    total_fp = {0: 0, 1: 0}
    total_fn = {0: 0, 1: 0}
    total_gt = {0: 0, 1: 0}

    for img_path in tqdm(img_files, desc=f"{split} conf={conf_thresh}", leave=False):
        gt_boxes, gt_classes = load_gt_boxes(label_dir, img_path.name)

        for cls in gt_classes:
            total_gt[cls] += 1

        results = model.predict(source=str(img_path), conf=conf_thresh, verbose=False)
        r = results[0]

        if r.boxes is not None and len(r.boxes) > 0:
            pred_boxes = r.boxes.xywhn.cpu().numpy()  # already normalized 0-1
            pred_classes = r.boxes.cls.cpu().numpy().astype(int)
            pred_confs = r.boxes.conf.cpu().numpy()

            tp_idx, fp_idx, fn_idx = greedy_match(pred_boxes, pred_classes, pred_confs,
                                                   gt_boxes, gt_classes, iou_thresh)

            for pi in tp_idx:
                total_tp[pred_classes[pi]] += 1
            for pi in fp_idx:
                total_fp[pred_classes[pi]] += 1
            for gi in fn_idx:
                total_fn[gt_classes[gi]] += 1
        else:
            for gi in range(len(gt_boxes)):
                total_fn[gt_classes[gi]] += 1

    # Compute metrics
    results = {}
    for cls in [0, 1]:
        tp = total_tp[cls]
        fp = total_fp[cls]
        fn = total_fn[cls]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results[CLASS_ID_TO_NAME[cls]] = {
            'tp': tp, 'fp': fp, 'fn': fn,
            'precision': precision, 'recall': recall, 'f1': f1,
            'gt_total': total_gt[cls]
        }

    # Overall
    tp_all = sum(total_tp.values())
    fp_all = sum(total_fp.values())
    fn_all = sum(total_fn.values())

    prec_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    rec_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
    f1_all = 2 * prec_all * rec_all / (prec_all + rec_all) if (prec_all + rec_all) > 0 else 0.0

    results['overall'] = {
        'tp': tp_all, 'fp': fp_all, 'fn': fn_all,
        'precision': prec_all, 'recall': rec_all, 'f1': f1_all
    }

    return results


def evaluate_split_labeled_only(model, split, conf_thresh, iou_thresh=DEFAULT_IOU_THRESH):
    """
    Evaluate model on labeled-only images (excluding empty-label images).
    """
    img_dir = DETECTION_DATA_DIR / split / "images"
    label_dir = DETECTION_DATA_DIR / split / "labels"

    img_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))

    # Filter out empty-label images
    labeled_files = []
    for img_path in img_files:
        label_path = label_dir / (img_path.stem + ".txt")
        if label_path.exists():
            with open(label_path, 'r') as f:
                content = f.read().strip()
            if content:  # non-empty label file
                labeled_files.append(img_path)

    total_tp = {0: 0, 1: 0}
    total_fp = {0: 0, 1: 0}
    total_fn = {0: 0, 1: 0}
    total_gt = {0: 0, 1: 0}

    for img_path in tqdm(labeled_files, desc=f"{split} labeled-only conf={conf_thresh}", leave=False):
        gt_boxes, gt_classes = load_gt_boxes(label_dir, img_path.name)

        for cls in gt_classes:
            total_gt[cls] += 1

        results = model.predict(source=str(img_path), conf=conf_thresh, verbose=False)
        r = results[0]

        if r.boxes is not None and len(r.boxes) > 0:
            pred_boxes = r.boxes.xywhn.cpu().numpy()
            pred_classes = r.boxes.cls.cpu().numpy().astype(int)
            pred_confs = r.boxes.conf.cpu().numpy()

            tp_idx, fp_idx, fn_idx = greedy_match(pred_boxes, pred_classes, pred_confs,
                                                   gt_boxes, gt_classes, iou_thresh)

            for pi in tp_idx:
                total_tp[pred_classes[pi]] += 1
            for pi in fp_idx:
                total_fp[pred_classes[pi]] += 1
            for gi in fn_idx:
                total_fn[gt_classes[gi]] += 1
        else:
            for gi in range(len(gt_boxes)):
                total_fn[gt_classes[gi]] += 1

    results = {}
    for cls in [0, 1]:
        tp = total_tp[cls]
        fp = total_fp[cls]
        fn = total_fn[cls]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results[CLASS_ID_TO_NAME[cls]] = {
            'tp': tp, 'fp': fp, 'fn': fn,
            'precision': precision, 'recall': recall, 'f1': f1,
            'gt_total': total_gt[cls]
        }

    tp_all = sum(total_tp.values())
    fp_all = sum(total_fp.values())
    fn_all = sum(total_fn.values())

    prec_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
    rec_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
    f1_all = 2 * prec_all * rec_all / (prec_all + rec_all) if (prec_all + rec_all) > 0 else 0.0

    results['overall'] = {
        'tp': tp_all, 'fp': fp_all, 'fn': fn_all,
        'precision': prec_all, 'recall': rec_all, 'f1': f1_all
    }

    return results, len(labeled_files)


def get_empty_label_images(split):
    """Get list of empty-label image names for a split."""
    label_dir = DETECTION_DATA_DIR / split / "labels"
    empty = []
    for label_path in label_dir.glob("*.txt"):
        with open(label_path, 'r') as f:
            content = f.read().strip()
        if not content:
            # Find corresponding image
            img_dir = DETECTION_DATA_DIR / split / "images"
            for ext in ['.jpg', '.png', '.jpeg']:
                img_path = img_dir / (label_path.stem + ext)
                if img_path.exists():
                    empty.append(img_path.name)
                    break
    return empty


def self_test():
    """
    Self-test: reproduce bird TP=132/177, drone TP=90/96 at conf 0.25 on TEST set.
    """
    print("=" * 60)
    print("SELF-TEST: Reproducing TEST set results at conf=0.25")
    print("=" * 60)

    model = YOLO(str(MODELS_DIR / "best_detector.pt"))
    results = evaluate_split(model, "test", 0.25, 0.5)

    bird_tp = results['Bird']['tp']
    bird_gt = results['Bird']['gt_total']
    drone_tp = results['drone']['tp']
    drone_gt = results['drone']['gt_total']

    print(f"\nResults at conf=0.25, IoU>=0.5 on TEST set:")
    print(f"  Bird:  TP={bird_tp}, GT={bird_gt}, Recall={results['Bird']['recall']:.4f}")
    print(f"  Drone: TP={drone_tp}, GT={drone_gt}, Recall={results['drone']['recall']:.4f}")
    print(f"  Overall: TP={results['overall']['tp']}, FP={results['overall']['fp']}, FN={results['overall']['fn']}")
    print(f"  Overall: P={results['overall']['precision']:.4f}, R={results['overall']['recall']:.4f}, F1={results['overall']['f1']:.4f}")

    expected_bird = 132
    expected_drone = 90

    print(f"\nExpected: Bird TP={expected_bird}/177, Drone TP={expected_drone}/96")

    if bird_tp == expected_bird and drone_tp == expected_drone:
        print("✓ SELF-TEST PASSED: Matches expected TP counts!")
        return True
    else:
        print(f"✗ SELF-TEST FAILED: Bird TP={bird_tp} (expected {expected_bird}), Drone TP={drone_tp} (expected {expected_drone})")
        return False


if __name__ == "__main__":
    success = self_test()
    exit(0 if success else 1)