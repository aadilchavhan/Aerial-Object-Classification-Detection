"""
YOLOv8 Data Check Script
Checks the object_detection_Dataset for:
- Folder layout and counts per split
- Image-label file matching
- Label format validation (5 values, class_id in {0,1}, boxes in 0..1, w/h > 0)
- Class distribution per split
- Box size distribution
- Cross-check with classification dataset
- Visual verification of 6 random labeled images
"""

import os
import json
import yaml
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import random
from tqdm import tqdm

# Config
DATA_ROOT = Path(r"C:\aerial-v2\object_detection_Dataset")
CLASSIFICATION_ROOT = Path(r"C:\aerial-v2\classification_dataset")
REPORTS_DIR = Path(r"C:\aerial-v2\reports")
FIGURES_DIR = Path(r"C:\aerial-v2\reports\figures")

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def read_data_yaml(path):
    """Read data.yaml and return class mapping."""
    with open(path, 'r') as f:
        data = yaml.safe_load(f)
    names = data.get('names', [])
    # Return class_id -> name mapping
    if isinstance(names, list):
        return {i: name for i, name in enumerate(names)}
    elif isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    return {}


def get_stems(folder):
    """Get stems (filename without extension) from a folder."""
    return {p.stem for p in folder.iterdir() if p.is_file()}


def check_split(image_dir, label_dir, split_name):
    """Check a single split (train/valid/test)."""
    image_stems = get_stems(image_dir)
    label_stems = get_stems(label_dir)

    # Matching
    matched = image_stems & label_stems
    images_no_label = image_stems - label_stems
    labels_no_image = label_stems - image_stems

    return {
        'split': split_name,
        'num_images': len(image_stems),
        'num_labels': len(label_stems),
        'num_matched': len(matched),
        'images_without_labels': list(images_no_label),
        'labels_without_images': list(labels_no_image),
        'matched_stems': matched
    }


def validate_labels(label_dir, matched_stems):
    """Validate label files for a split."""
    empty_files = 0
    malformed_lines = 0
    out_of_range_boxes = 0
    class_counts = defaultdict(int)
    images_with_class = defaultdict(set)
    boxes_per_image = []
    box_areas = []
    total_objects = 0

    for stem in tqdm(matched_stems, desc="Validating labels", leave=False):
        label_path = label_dir / f"{stem}.txt"
        if not label_path.exists():
            continue

        content = label_path.read_text().strip()
        if not content:
            empty_files += 1
            boxes_per_image.append(0)
            continue

        lines = content.split('\n')
        num_boxes = 0
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                malformed_lines += 1
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
            except ValueError:
                malformed_lines += 1
                continue

            # Check class_id
            if class_id not in {0, 1}:
                out_of_range_boxes += 1
                continue

            # Check box values in [0, 1]
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                out_of_range_boxes += 1
                continue

            # Check w, h > 0
            if w <= 0 or h <= 0:
                out_of_range_boxes += 1
                continue

            # Valid box
            class_counts[class_id] += 1
            images_with_class[class_id].add(stem)
            box_areas.append(w * h)
            num_boxes += 1
            total_objects += 1

        boxes_per_image.append(num_boxes)

    return {
        'empty_label_files': empty_files,
        'malformed_lines': malformed_lines,
        'out_of_range_boxes': out_of_range_boxes,
        'class_counts': dict(class_counts),
        'images_per_class': {k: len(v) for k, v in images_with_class.items()},
        'boxes_per_image': boxes_per_image,
        'box_areas': box_areas,
        'total_objects': total_objects
    }


def box_size_distribution(box_areas):
    """Compute box size distribution percentages."""
    if not box_areas:
        return {'<1%': 0, '<5%': 0, '>=5%': 0}
    areas = np.array(box_areas)
    total = len(areas)
    return {
        '<1%': float(np.sum(areas < 0.01) / total * 100),
        '<5%': float(np.sum(areas < 0.05) / total * 100),
        '>=5%': float(np.sum(areas >= 0.05) / total * 100)
    }


def check_classification_overlap(det_stems, class_root, split_name):
    """Check how many detection stems exist in classification dataset."""
    class_split = class_root / split_name
    class_stems = set()
    if class_split.exists():
        for class_dir in class_split.iterdir():
            if class_dir.is_dir():
                class_stems.update(get_stems(class_dir))
    overlap = det_stems & class_stems
    return len(overlap), len(det_stems), len(class_stems)


def draw_label_check(images_dir, labels_dir, matched_stems, class_names, output_path, n=6):
    """Draw 6 random images with their bounding boxes."""
    selected = random.sample(list(matched_stems), min(n, len(matched_stems)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, stem in enumerate(selected):
        ax = axes[idx]
        img_path = images_dir / f"{stem}.jpg"
        if not img_path.exists():
            # Try other extensions
            for ext in ['.png', '.jpeg', '.JPG', '.PNG']:
                alt = images_dir / f"{stem}{ext}"
                if alt.exists():
                    img_path = alt
                    break

        if not img_path.exists():
            ax.text(0.5, 0.5, f"Image not found: {stem}", ha='center', va='center')
            ax.axis('off')
            continue

        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        label_path = labels_dir / f"{stem}.txt"
        boxes = []
        if label_path.exists():
            content = label_path.read_text().strip()
            if content:
                for line in content.split('\n'):
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            class_id = int(parts[0])
                            x, y, bw, bh = map(float, parts[1:5])
                            # Convert from normalized center x,y,w,h to pixel coords
                            x1 = int((x - bw/2) * w)
                            y1 = int((y - bh/2) * h)
                            x2 = int((x + bw/2) * w)
                            y2 = int((y + bh/2) * h)
                            boxes.append((class_id, x1, y1, x2, y2))
                        except ValueError:
                            pass

        ax.imshow(img)
        ax.set_title(f"{stem}")
        ax.axis('off')

        for class_id, x1, y1, x2, y2 in boxes:
            class_name = class_names.get(class_id, f"class_{class_id}")
            color = 'red' if class_id == 0 else 'blue'
            rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                     linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
            ax.text(x1, y1-5, class_name, color=color, fontsize=8,
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))

    plt.suptitle("YOLO Label Verification - 6 Random Images", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_class_distribution(split_stats, class_names, output_path):
    """Plot class distribution per split."""
    splits = ['train', 'valid', 'test']
    class_ids = sorted(class_names.keys())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Objects per class per split
    ax = axes[0]
    x = np.arange(len(splits))
    width = 0.35
    for i, class_id in enumerate(class_ids):
        counts = [split_stats[s]['class_counts'].get(class_id, 0) for s in splits]
        offset = (i - 0.5) * width
        ax.bar(x + offset, counts, width, label=class_names[class_id])
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel('Number of Objects')
    ax.set_title('Objects per Class per Split')
    ax.legend()

    # Images per class per split
    ax = axes[1]
    for i, class_id in enumerate(class_ids):
        counts = [split_stats[s]['images_per_class'].get(class_id, 0) for s in splits]
        offset = (i - 0.5) * width
        ax.bar(x + offset, counts, width, label=class_names[class_id])
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel('Number of Images')
    ax.set_title('Images per Class per Split')
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    print("=" * 60)
    print("YOLOv8 Data Check - Object Detection Dataset")
    print("=" * 60)

    # 1. Read data.yaml
    data_yaml_path = DATA_ROOT / "data.yaml"
    class_names = read_data_yaml(data_yaml_path)
    print(f"\nClass mapping from data.yaml: {class_names}")

    # 2. Check folder layout
    splits = ['train', 'valid', 'test']
    split_stats = {}

    for split in splits:
        img_dir = DATA_ROOT / split / "images"
        lbl_dir = DATA_ROOT / split / "labels"
        print(f"\n--- {split.upper()} ---")
        print(f"Images dir: {img_dir.exists()}, Labels dir: {lbl_dir.exists()}")

        stats = check_split(img_dir, lbl_dir, split)
        print(f"Images: {stats['num_images']}, Labels: {stats['num_labels']}, Matched: {stats['num_matched']}")
        if stats['images_without_labels']:
            print(f"  Images without labels: {len(stats['images_without_labels'])}")
        if stats['labels_without_images']:
            print(f"  Labels without images: {len(stats['labels_without_images'])}")

        # Validate labels
        val = validate_labels(lbl_dir, stats['matched_stems'])
        stats.update(val)

        print(f"Empty label files: {val['empty_label_files']}")
        print(f"Malformed lines: {val['malformed_lines']}")
        print(f"Out-of-range boxes: {val['out_of_range_boxes']}")
        print(f"Class counts: {val['class_counts']}")
        print(f"Images per class: {val['images_per_class']}")

        boxes = val['boxes_per_image']
        if boxes:
            print(f"Boxes per image: mean={np.mean(boxes):.2f}, max={np.max(boxes)}")
        else:
            print("Boxes per image: N/A")

        dist = box_size_distribution(val['box_areas'])
        stats['box_size_dist'] = dist
        print(f"Box size dist: <1%={dist['<1%']:.1f}%, <5%={dist['<5%']:.1f}%, >=5%={dist['>=5%']:.1f}%")

        # Check overlap with classification dataset
        overlap_count, det_count, class_count = check_classification_overlap(
            stats['matched_stems'], CLASSIFICATION_ROOT, split
        )
        stats['classification_overlap'] = {
            'overlap': overlap_count,
            'detection_total': det_count,
            'classification_total': class_count
        }
        print(f"Overlap with classification dataset: {overlap_count}/{det_count} detection stems found in classification")

        split_stats[split] = stats

    # 3. Draw label verification images (using train split)
    train_img_dir = DATA_ROOT / "train" / "images"
    train_lbl_dir = DATA_ROOT / "train" / "labels"
    draw_label_check(train_img_dir, train_lbl_dir, split_stats['train']['matched_stems'],
                     class_names, FIGURES_DIR / "yolo_label_check.png")
    print(f"\nSaved label verification to {FIGURES_DIR / 'yolo_label_check.png'}")

    # 4. Plot class distribution
    plot_class_distribution(split_stats, class_names, FIGURES_DIR / "yolo_class_distribution.png")
    print(f"Saved class distribution to {FIGURES_DIR / 'yolo_class_distribution.png'}")

    # 5. Save full report
    report = {
        'data_yaml_class_mapping': class_names,
        'assignment_expected': {'train': 2662, 'valid': 442, 'test': 215, 'total': 3319},
        'earlier_check': {'train': 2728, 'valid': 448, 'test': 224, 'total': 3400},
        'actual_counts': {s: split_stats[s]['num_matched'] for s in splits},
        'total_actual': sum(split_stats[s]['num_matched'] for s in splits),
        'split_details': {}
    }

    for split in splits:
        s = split_stats[split]
        report['split_details'][split] = {
            'num_images': s['num_images'],
            'num_labels': s['num_labels'],
            'num_matched': s['num_matched'],
            'images_without_labels': len(s['images_without_labels']),
            'labels_without_images': len(s['labels_without_images']),
            'empty_label_files': s['empty_label_files'],
            'malformed_lines': s['malformed_lines'],
            'out_of_range_boxes': s['out_of_range_boxes'],
            'class_counts': s['class_counts'],
            'images_per_class': s['images_per_class'],
            'boxes_per_image_mean': float(np.mean(s['boxes_per_image'])) if s['boxes_per_image'] else 0,
            'boxes_per_image_max': int(np.max(s['boxes_per_image'])) if s['boxes_per_image'] else 0,
            'box_size_distribution': s['box_size_dist'],
            'classification_overlap': s['classification_overlap']
        }

    report_path = REPORTS_DIR / "yolo_data_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full report to {report_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Assignment PDF expected: 2662/442/215 = 3319")
    print(f"Earlier check found:     2728/448/224 = 3400")
    actual = report['actual_counts']
    print(f"Actual counts:           {actual['train']}/{actual['valid']}/{actual['test']} = {report['total_actual']}")
    print(f"\nClass mapping confirmed: 0 = {class_names.get(0, '?')}, 1 = {class_names.get(1, '?')}")

    return report


if __name__ == "__main__":
    main()