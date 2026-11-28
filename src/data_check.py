"""
Dataset verification script for classification_dataset.
Checks class distribution, image integrity, duplicates, and data leakage.
"""
import json
import hashlib
from pathlib import Path
from collections import Counter
from PIL import Image
import imagehash
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))
from src.config import CLASSIFICATION_DATA_DIR, REPORTS_DIR, FIGURES_DIR, CLASS_NAMES

EXPECTED_COUNTS = {
    'train': {'bird': 1414, 'drone': 1248},
    'valid': {'bird': 217, 'drone': 225},
    'test': {'bird': 121, 'drone': 94}
}

def compute_md5(filepath):
    """Compute MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def get_image_info(image_path):
    """Try to open image with PIL, return (success, width, height, channels, error_msg)."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        with Image.open(image_path) as img:
            img.load()
            w, h = img.size
            channels = len(img.getbands())
            return True, w, h, channels, None
    except Exception as e:
        return False, 0, 0, 0, str(e)

def collect_dataset_info(data_dir):
    """Walk dataset and collect info for each image."""
    records = []
    corrupt_files = []
    size_counter = Counter()
    channel_counter = Counter()

    for split in ['train', 'valid', 'test']:
        split_dir = data_dir / split
        if not split_dir.exists():
            continue
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue
            for img_path in class_dir.rglob('*'):
                if img_path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp', '.tiff'):
                    continue
                success, w, h, c, err = get_image_info(img_path)
                if not success:
                    corrupt_files.append({'path': str(img_path), 'error': err})
                    continue
                md5_hash = compute_md5(img_path)
                try:
                    with Image.open(img_path) as img:
                        dhash = str(imagehash.dhash(img, hash_size=8))
                except Exception:
                    dhash = None
                records.append({
                    'path': str(img_path),
                    'split': split,
                    'class': class_name,
                    'width': w,
                    'height': h,
                    'channels': c,
                    'md5': md5_hash,
                    'dhash': dhash
                })
                size_counter[(w, h)] += 1
                channel_counter[c] += 1
    return records, corrupt_files, size_counter, channel_counter

def check_duplicates(records):
    """Check for exact (MD5) and near (dhash) duplicates."""
    # Exact duplicates by MD5
    md5_to_paths = {}
    for r in records:
        md5_to_paths.setdefault(r['md5'], []).append(r)
    exact_dupes = {md5: paths for md5, paths in md5_to_paths.items() if len(paths) > 1}

    # Near duplicates by dhash (train vs valid/test)
    train_records = [r for r in records if r['split'] == 'train' and r['dhash']]
    valid_records = [r for r in records if r['split'] == 'valid' and r['dhash']]
    test_records = [r for r in records if r['split'] == 'test' and r['dhash']]

    near_dupes_tv = []  # train-valid
    near_dupes_tt = []  # train-test

    def hamming_dist(h1, h2):
        return sum(c1 != c2 for c1, c2 in zip(h1, h2))

    for tr in train_records:
        for vr in valid_records:
            if hamming_dist(tr['dhash'], vr['dhash']) <= 5:
                near_dupes_tv.append({
                    'train': tr['path'], 'train_class': tr['class'],
                    'valid': vr['path'], 'valid_class': vr['class'],
                    'distance': hamming_dist(tr['dhash'], vr['dhash'])
                })
        for te in test_records:
            if hamming_dist(tr['dhash'], te['dhash']) <= 5:
                near_dupes_tt.append({
                    'train': tr['path'], 'train_class': tr['class'],
                    'test': te['path'], 'test_class': te['class'],
                    'distance': hamming_dist(tr['dhash'], te['dhash'])
                })

    return exact_dupes, near_dupes_tv, near_dupes_tt

def compute_class_weights(counts_per_split):
    """Compute class weights: total / (2 * class_count) per split."""
    weights = {}
    for split, class_counts in counts_per_split.items():
        total = sum(class_counts.values())
        weights[split] = {
            cls: total / (2 * count) if count > 0 else 0.0
            for cls, count in class_counts.items()
        }
    return weights

def save_plots(records, corrupt_files, near_dupes_tv, near_dupes_tt, counts_per_split, class_weights):
    """Generate and save visualization plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution per split
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, split in enumerate(['train', 'valid', 'test']):
        ax = axes[i]
        classes = CLASS_NAMES
        counts = [counts_per_split[split].get(c, 0) for c in classes]
        bars = ax.bar(classes, counts, color=['skyblue', 'salmon'])
        ax.set_title(f'{split.capitalize()} Distribution')
        ax.set_ylabel('Count')
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    str(count), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'class_distribution.png', dpi=150)
    plt.close()

    # 2. Sample images (5 per class from train)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_records = [r for r in records if r['split'] == 'train' and r['class'] == class_name][:5]
        for j, rec in enumerate(class_records):
            ax = axes[class_idx, j]
            try:
                with Image.open(rec['path']) as img:
                    ax.imshow(img)
            except Exception:
                ax.text(0.5, 0.5, 'Failed to load', ha='center', va='center')
            ax.set_title(f"{class_name}\n{rec['width']}x{rec['height']}")
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'sample_images.png', dpi=150)
    plt.close()

    # 3. Leakage examples (near-duplicate pairs)
    all_near_dupes = near_dupes_tv + near_dupes_tt
    if all_near_dupes:
        num_pairs = min(6, len(all_near_dupes))
        fig, axes = plt.subplots(num_pairs, 2, figsize=(8, 3 * num_pairs))
        if num_pairs == 1:
            axes = axes.reshape(1, 2)
        for i, pair in enumerate(all_near_dupes[:num_pairs]):
            for j, key in enumerate(['train', 'valid' if 'valid' in pair else 'test']):
                ax = axes[i, j]
                try:
                    with Image.open(pair[key]) as img:
                        ax.imshow(img)
                except Exception:
                    ax.text(0.5, 0.5, 'Failed to load', ha='center', va='center')
                split_name = key.capitalize()
                cls = pair.get(f'{key}_class', 'unknown')
                dist = pair.get('distance', '?')
                ax.set_title(f"{split_name}: {cls}\nDist: {dist}")
                ax.axis('off')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'leakage_examples.png', dpi=150)
        plt.close()

def main():
    print("Starting dataset check...")
    records, corrupt_files, size_counter, channel_counter = collect_dataset_info(CLASSIFICATION_DATA_DIR)

    # Count per split per class
    counts_per_split = {split: Counter() for split in ['train', 'valid', 'test']}
    for r in records:
        counts_per_split[r['split']][r['class']] += 1

    # Print counts table
    print("\n=== Image Counts per Split per Class ===")
    print(f"{'Split':<10} {'Bird':<10} {'Drone':<10} {'Total':<10}")
    print("-" * 40)
    for split in ['train', 'valid', 'test']:
        bird_c = counts_per_split[split].get('bird', 0)
        drone_c = counts_per_split[split].get('drone', 0)
        total = bird_c + drone_c
        print(f"{split:<10} {bird_c:<10} {drone_c:<10} {total:<10}")

    # Check against expected
    print("\n=== Mismatch vs Expected ===")
    for split in ['train', 'valid', 'test']:
        for cls in CLASS_NAMES:
            expected = EXPECTED_COUNTS[split][cls]
            actual = counts_per_split[split].get(cls, 0)
            if actual != expected:
                print(f"  MISMATCH: {split} {cls}: expected {expected}, got {actual}")

    # Imbalance ratio and class weights
    class_weights = compute_class_weights(counts_per_split)
    print("\n=== Imbalance Ratio (max/min) and Class Weights ===")
    for split in ['train', 'valid', 'test']:
        counts = [counts_per_split[split].get(c, 0) for c in CLASS_NAMES]
        if min(counts) > 0:
            ratio = max(counts) / min(counts)
        else:
            ratio = float('inf')
        print(f"  {split}: imbalance ratio = {ratio:.2f}, weights = {class_weights[split]}")

    # Corrupt files
    print(f"\n=== Corrupt Files: {len(corrupt_files)} ===")
    for cf in corrupt_files[:5]:
        print(f"  {cf['path']}: {cf['error']}")

    # Exact duplicates
    exact_dupes, near_dupes_tv, near_dupes_tt = check_duplicates(records)
    print(f"\n=== Exact Duplicates (MD5): {len(exact_dupes)} groups ===")
    for md5, paths in list(exact_dupes.items())[:5]:
        print(f"  MD5 {md5[:8]}...: {[p['path'] for p in paths]}")

    # Near duplicates
    print(f"\n=== Near Duplicates (dhash, Hamming <= 5) ===")
    print(f"  Train-Valid pairs: {len(near_dupes_tv)}")
    print(f"  Train-Test pairs:  {len(near_dupes_tt)}")

    # Percentage of test images with near-duplicate in train
    test_records = [r for r in records if r['split'] == 'test']
    valid_records_list = [r for r in records if r['split'] == 'valid']
    test_with_near_dupe = set(p['test'] for p in near_dupes_tt)
    valid_with_near_dupe = set(p['valid'] for p in near_dupes_tv)
    pct = (len(test_with_near_dupe) / len(test_records) * 100) if test_records else 0
    valid_pct = (len(valid_with_near_dupe) / len(valid_records_list) * 100) if valid_records_list else 0
    print(f"  Test images with near-duplicate in train: {len(test_with_near_dupe)}/{len(test_records)} = {pct:.1f}%")
    print(f"  Valid images with near-duplicate in train: {len(valid_with_near_dupe)}/{len(valid_records_list)} = {valid_pct:.1f}%")

    # Class label mismatch in near-duplicate pairs
    tv_mismatch = sum(1 for p in near_dupes_tv if p['train_class'] != p['valid_class'])
    tt_mismatch = sum(1 for p in near_dupes_tt if p['train_class'] != p['test_class'])
    total_mismatch = tv_mismatch + tt_mismatch
    print(f"  Pairs with different class labels: {total_mismatch} (train-valid: {tv_mismatch}, train-test: {tt_mismatch})")

    # Build leakage lists for JSON
    test_leakage = []
    for p in near_dupes_tt:
        test_leakage.append({
            'test_image': p['test'],
            'train_match': p['train'],
            'hamming_distance': p['distance'],
            'class_match': p['train_class'] == p['test_class'],
            'test_class': p['test_class'],
            'train_class': p['train_class']
        })

    valid_leakage = []
    for p in near_dupes_tv:
        valid_leakage.append({
            'valid_image': p['valid'],
            'train_match': p['train'],
            'hamming_distance': p['distance'],
            'class_match': p['train_class'] == p['valid_class'],
            'valid_class': p['valid_class'],
            'train_class': p['train_class']
        })

    leakage_lists = {
        'test_images_with_near_dupe_in_train': test_leakage,
        'valid_images_with_near_dupe_in_train': valid_leakage,
        'summary': {
            'distinct_test_affected': len(test_with_near_dupe),
            'distinct_test_percentage': round(pct, 2),
            'distinct_valid_affected': len(valid_with_near_dupe),
            'distinct_valid_percentage': round(valid_pct, 2),
            'total_pairs_with_class_mismatch': total_mismatch,
            'train_valid_mismatch': tv_mismatch,
            'train_test_mismatch': tt_mismatch
        }
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / 'leakage_lists.json', 'w') as f:
        json.dump(leakage_lists, f, indent=2)
    print(f"Leakage lists saved to {REPORTS_DIR / 'leakage_lists.json'}")

    # Image size/channel distribution
    print(f"\n=== Image Size Distribution (top 10) ===")
    for (w, h), cnt in size_counter.most_common(10):
        print(f"  {w}x{h}: {cnt}")
    print(f"\n=== Channel Distribution ===")
    for ch, cnt in channel_counter.most_common():
        print(f"  {ch} channels: {cnt}")

    # Save plots
    save_plots(records, corrupt_files, near_dupes_tv, near_dupes_tt, counts_per_split, class_weights)
    print(f"\nPlots saved to {FIGURES_DIR}")

    # Save JSON report
    report = {
        'counts_per_split': {s: dict(c) for s, c in counts_per_split.items()},
        'expected_counts': EXPECTED_COUNTS,
        'class_weights': class_weights,
        'imbalance_ratios': {
            s: max(counts_per_split[s].values()) / min(counts_per_split[s].values())
            if min(counts_per_split[s].values()) > 0 else float('inf')
            for s in ['train', 'valid', 'test']
        },
        'corrupt_files': corrupt_files,
        'exact_duplicate_groups': len(exact_dupes),
        'exact_duplicate_details': {k: [p['path'] for p in v] for k, v in exact_dupes.items()},
        'near_duplicates_train_valid': len(near_dupes_tv),
        'near_duplicates_train_test': len(near_dupes_tt),
        'near_duplicate_details_train_valid': near_dupes_tv,
        'near_duplicate_details_train_test': near_dupes_tt,
        'test_images_with_near_dupe_in_train': len(test_with_near_dupe),
        'test_total': len(test_records),
        'test_near_dupe_percentage': pct,
        'size_distribution': {f"{w}x{h}": c for (w, h), c in size_counter.items()},
        'channel_distribution': dict(channel_counter)
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / 'data_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to {REPORTS_DIR / 'data_report.json'}")

    # Return key numbers for step decision
    return {
        'counts_per_split': counts_per_split,
        'class_weights': class_weights,
        'corrupt_count': len(corrupt_files),
        'exact_dupe_groups': len(exact_dupes),
        'near_dupe_tv': len(near_dupes_tv),
        'near_dupe_tt': len(near_dupes_tt),
        'test_near_dupe_pct': pct
    }

if __name__ == '__main__':
    results = main()
    # Print summary for easy reading
    print("\n=== SUMMARY ===")
    print(f"Counts: { {s: dict(c) for s, c in results['counts_per_split'].items()} }")
    print(f"Class weights: {results['class_weights']}")
    print(f"Corrupt files: {results['corrupt_count']}")
    print(f"Exact duplicate groups: {results['exact_dupe_groups']}")
    print(f"Near duplicates train-valid: {results['near_dupe_tv']}")
    print(f"Near duplicates train-test: {results['near_dupe_tt']}")
    print(f"Test near-duplicate %: {results['test_near_dupe_pct']:.1f}%")