"""
STEP 8c: Uncertainty band analysis for VALID and TEST sets.
Analyzes how many images fall inside the uncertainty band [0.20, 0.80]
and computes accuracy inside and outside the band.
"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import UNCERTAIN_LOW, UNCERTAIN_HIGH
from data_loader import get_datasets
from predict import load_best_model


def load_leakage_info():
    """Load leakage info for clean test subset."""
    leakage_path = Path(__file__).parent.parent / "reports" / "leakage_lists.json"
    with open(leakage_path, "r") as f:
        return json.load(f)


def get_split_file_paths_and_labels(data_dir: Path, split: str):
    """Get file paths and labels for a split in order matching image_dataset_from_directory."""
    split_dir = data_dir / split
    file_paths = []
    labels = []

    # Sort to match dataset order (class order: bird=0, drone=1)
    for class_name in sorted(["bird", "drone"]):
        class_dir = split_dir / class_name
        if class_dir.exists():
            for img_path in sorted(class_dir.glob("*")):
                file_paths.append(str(img_path))
                labels.append(1 if class_name == "drone" else 0)

    return file_paths, np.array(labels)


def evaluate_split(model, dataset, file_paths, labels, split_name, leakage=None):
    """Evaluate a split and compute uncertainty band statistics."""
    print(f"\n=== Evaluating {split_name} set ===")

    # Get predictions
    probs = model.predict(dataset, verbose=0).flatten()
    preds = (probs >= 0.5).astype(int)

    # Compute overall metrics
    correct = (preds == labels).astype(int)
    accuracy = correct.mean()

    # Determine which samples are in the uncertainty band
    in_band = (probs >= UNCERTAIN_LOW) & (probs <= UNCERTAIN_HIGH)
    n_in_band = in_band.sum()
    n_total = len(labels)
    n_out_band = n_total - n_in_band

    print(f"  Total images: {n_total}")
    print(f"  In uncertainty band [{UNCERTAIN_LOW:.2f}, {UNCERTAIN_HIGH:.2f}]: {n_in_band} ({n_in_band/n_total*100:.1f}%)")
    print(f"  Outside band: {n_out_band} ({n_out_band/n_total*100:.1f}%)")

    # Accuracy inside band
    if n_in_band > 0:
        in_band_correct = correct[in_band].sum()
        in_band_acc = in_band_correct / n_in_band
        print(f"  Accuracy INSIDE band: {in_band_acc:.4f} ({in_band_correct}/{n_in_band})")
    else:
        in_band_acc = None
        print(f"  Accuracy INSIDE band: N/A (no samples)")

    # Accuracy outside band
    if n_out_band > 0:
        out_band_correct = correct[~in_band].sum()
        out_band_acc = out_band_correct / n_out_band
        print(f"  Accuracy OUTSIDE band: {out_band_acc:.4f} ({out_band_correct}/{n_out_band})")
    else:
        out_band_acc = None
        print(f"  Accuracy OUTSIDE band: N/A (no samples)")

    # Breakdown by class
    bird_mask = (labels == 0)
    drone_mask = (labels == 1)

    print(f"\n  Bird images (label=0): {bird_mask.sum()}")
    bird_in_band = in_band & bird_mask
    if bird_mask.sum() > 0:
        print(f"    In band: {bird_in_band.sum()} ({bird_in_band.sum()/bird_mask.sum()*100:.1f}%)")
        if bird_in_band.sum() > 0:
            bird_in_acc = correct[bird_in_band].mean()
            print(f"    Accuracy in band: {bird_in_acc:.4f}")

    drone_in_band = in_band & drone_mask
    if drone_mask.sum() > 0:
        print(f"    In band: {drone_in_band.sum()} ({drone_in_band.sum()/drone_mask.sum()*100:.1f}%)")
        if drone_in_band.sum() > 0:
            drone_in_acc = correct[drone_in_band].mean()
            print(f"    Accuracy in band: {drone_in_acc:.4f}")

    # Return results for JSON
    return {
        "n_total": int(n_total),
        "n_in_band": int(n_in_band),
        "n_out_band": int(n_out_band),
        "pct_in_band": float(n_in_band / n_total * 100),
        "accuracy_overall": float(accuracy),
        "accuracy_in_band": float(in_band_acc) if in_band_acc is not None else None,
        "accuracy_out_band": float(out_band_acc) if out_band_acc is not None else None,
    }


def main():
    # Load model
    print("Loading model...")
    model = load_best_model()
    print(f"Model loaded: {model.count_params():,} params")

    # Get datasets (no shuffle, no augment)
    print("Loading datasets...")
    _, valid_ds, test_ds = get_datasets()

    # Get file paths and labels
    data_root = Path(__file__).parent.parent / "classification_dataset"
    valid_paths, valid_labels = get_split_file_paths_and_labels(data_root, "valid")
    test_paths, test_labels = get_split_file_paths_and_labels(data_root, "test")

    print(f"VALID: {len(valid_paths)} images, {valid_labels.sum()} drone")
    print(f"TEST: {len(test_paths)} images, {test_labels.sum()} drone")

    # Evaluate VALID set
    valid_results = evaluate_split(model, valid_ds, valid_paths, valid_labels, "VALID")

    # Evaluate TEST set
    test_results = evaluate_split(model, test_ds, test_paths, test_labels, "TEST")

    # Also evaluate CLEAN TEST subset
    print("\n=== Evaluating CLEAN TEST subset ===")
    leakage = load_leakage_info()

    # Test images with near-duplicate in train
    leaked_test_paths = set()
    for item in leakage.get("test_images_with_near_dupe_in_train", []):
        path = Path(item["test_image"])
        normalized = "/".join(path.parts[-3:])
        leaked_test_paths.add(normalized)

    # Normalize test_paths and find clean indices
    clean_test_indices = []
    for i, p in enumerate(test_paths):
        path = Path(p)
        normalized = "/".join(path.parts[-3:])
        if normalized not in leaked_test_paths:
            clean_test_indices.append(i)

    if clean_test_indices:
        clean_paths = [test_paths[i] for i in clean_test_indices]
        clean_labels = test_labels[clean_test_indices]

        # Create a dataset for clean test images
        # We'll just evaluate using the model directly on the preprocessed images
        clean_probs = []
        for path in clean_paths:
            from predict import preprocess_image
            img_tensor = preprocess_image(path)
            prob = float(model.predict(img_tensor, verbose=0)[0][0])
            clean_probs.append(prob)
        clean_probs = np.array(clean_probs)
        clean_preds = (clean_probs >= 0.5).astype(int)
        clean_correct = (clean_preds == clean_labels).astype(int)
        clean_accuracy = clean_correct.mean()

        # Uncertainty band for clean subset
        clean_in_band = (clean_probs >= UNCERTAIN_LOW) & (clean_probs <= UNCERTAIN_HIGH)
        clean_n_in_band = clean_in_band.sum()
        clean_n_total = len(clean_labels)
        clean_n_out_band = clean_n_total - clean_n_in_band

        print(f"  Clean test images: {clean_n_total}")
        print(f"  In uncertainty band: {clean_n_in_band} ({clean_n_in_band/clean_n_total*100:.1f}%)")
        print(f"  Outside band: {clean_n_out_band} ({clean_n_out_band/clean_n_total*100:.1f}%)")

        if clean_n_in_band > 0:
            clean_in_band_acc = clean_correct[clean_in_band].mean()
            print(f"  Accuracy INSIDE band: {clean_in_band_acc:.4f}")
        else:
            clean_in_band_acc = None

        if clean_n_out_band > 0:
            clean_out_band_acc = clean_correct[~clean_in_band].mean()
            print(f"  Accuracy OUTSIDE band: {clean_out_band_acc:.4f}")
        else:
            clean_out_band_acc = None

        clean_results = {
            "n_total": int(clean_n_total),
            "n_in_band": int(clean_n_in_band),
            "n_out_band": int(clean_n_out_band),
            "pct_in_band": float(clean_n_in_band / clean_n_total * 100),
            "accuracy_overall": float(clean_accuracy),
            "accuracy_in_band": float(clean_in_band_acc) if clean_in_band_acc is not None else None,
            "accuracy_out_band": float(clean_out_band_acc) if clean_out_band_acc is not None else None,
        }
    else:
        clean_results = None
        print("  No clean test images found")

    # Save results
    results = {
        "uncertain_band": {
            "low": UNCERTAIN_LOW,
            "high": UNCERTAIN_HIGH,
        },
        "valid": valid_results,
        "test": test_results,
        "clean_test": clean_results,
    }

    output_path = Path(__file__).parent.parent / "reports" / "uncertainty_band.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()