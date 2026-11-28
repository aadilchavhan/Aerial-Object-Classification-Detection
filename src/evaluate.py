"""
Evaluation utilities for Aerial Object Classification models.
Computes metrics, generates plots, and saves predictions.
"""
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import cv2


def wilson_ci(successes: int, trials: int, confidence: float = 0.95) -> Tuple[float, float]:
    """
    Wilson score interval for binomial proportion.

    Args:
        successes: Number of successes (e.g., correct predictions)
        trials: Total number of trials
        confidence: Confidence level (default 0.95)

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    if trials == 0:
        return (0.0, 1.0)

    z = 1.96  # For 95% confidence
    if confidence == 0.99:
        z = 2.576
    elif confidence == 0.90:
        z = 1.645

    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    half_width = (z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))) / denominator

    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def load_model_compat(model_path: str) -> tf.keras.Model:
    """Load a model, trying .keras first then _compat.keras."""
    path = Path(model_path)
    compat_path = path.parent / (path.stem + '_compat.keras')

    if compat_path.exists():
        return tf.keras.models.load_model(str(compat_path))
    return tf.keras.models.load_model(str(path))


def evaluate_model_on_dataset(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    file_paths: List[str],
    labels: np.ndarray
) -> Dict:
    """
    Evaluate model on a dataset.

    Args:
        model: Trained Keras model
        dataset: tf.data.Dataset yielding (images, labels) - no shuffle, no augment
        file_paths: List of image file paths in same order as dataset
        labels: True labels array

    Returns:
        Dictionary with metrics and predictions
    """
    # Get predictions
    probs = model.predict(dataset, verbose=0).flatten()
    preds = (probs >= 0.5).astype(int)

    # Verify alignment: check that label from path matches dataset label
    for i, path in enumerate(file_paths):
        path_label = 1 if Path(path).parent.name == 'drone' else 0
        if path_label != labels[i]:
            raise ValueError(f"Label mismatch at index {i}: path label={path_label}, dataset label={labels[i]}")

    # Compute metrics
    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, pos_label=1, zero_division=0)
    recall = recall_score(labels, preds, pos_label=1, zero_division=0)
    f1 = f1_score(labels, preds, pos_label=1, zero_division=0)
    bird_recall = recall_score(labels, preds, pos_label=0, zero_division=0)
    auc = roc_auc_score(labels, probs)
    cm = confusion_matrix(labels, preds)

    # Wilson CI for accuracy and drone recall
    correct = int(acc * len(labels))
    acc_ci = wilson_ci(correct, len(labels))

    tp = int(recall * labels.sum()) if labels.sum() > 0 else 0
    recall_ci = wilson_ci(tp, int(labels.sum())) if labels.sum() > 0 else (0.0, 1.0)

    return {
        'probabilities': probs.tolist(),
        'predictions': preds.tolist(),
        'accuracy': float(acc),
        'drone_precision': float(precision),
        'drone_recall': float(recall),
        'drone_f1': float(f1),
        'bird_recall': float(bird_recall),
        'auc': float(auc),
        'confusion_matrix': cm.tolist(),
        'accuracy_ci': acc_ci,
        'drone_recall_ci': recall_ci,
    }


def measure_inference_time(model: tf.keras.Model, input_shape: Tuple = (1, 224, 224, 3),
                          warmup: int = 5, runs: int = 100) -> float:
    """
    Measure average inference time per image (batch size 1).

    Args:
        model: Keras model
        input_shape: Input shape for dummy data
        warmup: Number of warm-up runs
        runs: Number of timed runs

    Returns:
        Average inference time in milliseconds
    """
    # Create dummy input (randint doesn't support float32 dtype)
    dummy = np.random.randint(0, 256, input_shape).astype(np.float32)

    # Warm-up
    for _ in range(warmup):
        _ = model.predict(dummy, verbose=0)

    # Timed runs
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        _ = model.predict(dummy, verbose=0)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms

    return float(np.mean(times))


def get_file_paths_and_labels(data_dir: Path, split: str) -> Tuple[List[str], np.ndarray]:
    """Get file paths and labels for a split in order matching image_dataset_from_directory."""
    split_dir = data_dir / split
    file_paths = []
    labels = []

    # Sort to match dataset order (class order: bird=0, drone=1)
    for class_name in sorted(['bird', 'drone']):
        class_dir = split_dir / class_name
        if class_dir.exists():
            for img_path in sorted(class_dir.glob('*')):
                file_paths.append(str(img_path))
                labels.append(1 if class_name == 'drone' else 0)

    return file_paths, np.array(labels)


def save_predictions_csv(file_paths: List[str], true_labels: np.ndarray,
                        probs: np.ndarray, output_path: str):
    """Save per-image predictions to CSV."""
    import csv
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'true_label', 'probability', 'predicted_label'])
        for path, true_label, prob in zip(file_paths, true_labels, probs):
            pred_label = int(prob >= 0.5)
            writer.writerow([path, int(true_label), float(prob), pred_label])


def plot_confusion_matrix(cm: np.ndarray, model_name: str, split: str, output_path: str):
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = ['bird', 'drone']
    ax.set(xticks=np.arange(2), yticks=np.arange(2),
           xticklabels=classes, yticklabels=classes,
           title=f'{model_name} - {split} Confusion Matrix',
           ylabel='True label', xlabel='Predicted label')

    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curves(models_metrics: Dict, output_path: str):
    """Plot ROC curves for all models on one plot (test set)."""
    plt.figure(figsize=(8, 6))

    for model_name, metrics in models_metrics.items():
        if 'test' in metrics and 'fpr' in metrics['test'] and 'tpr' in metrics['test']:
            plt.plot(metrics['test']['fpr'], metrics['test']['tpr'],
                    label=f"{model_name} (AUC={metrics['test']['auc']:.3f})")

    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (Test Set)')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_misclassified_grid(model_name: str, file_paths: List[str], true_labels: np.ndarray,
                           probs: np.ndarray, output_path: str, max_images: int = 8):
    """
    Plot grid of misclassified images with true/predicted labels and probability.
    Converts labels to Python ints to avoid TypeError.
    """
    preds = (probs >= 0.5).astype(int)
    misclassified_idx = np.where(preds != true_labels)[0]

    if len(misclassified_idx) == 0:
        print(f"No misclassified images for {model_name}")
        return

    # Select up to max_images
    selected_idx = misclassified_idx[:max_images]
    n_images = len(selected_idx)

    # Calculate grid size
    cols = min(4, n_images)
    rows = math.ceil(n_images / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    if n_images == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, idx in enumerate(selected_idx):
        ax = axes[i]
        img_path = file_paths[idx]
        true_label = int(true_labels[idx])
        pred_label = int(preds[idx])
        prob = float(probs[idx])

        # Load and display image
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, 'Image not found', ha='center', va='center')

        label_names = ['bird', 'drone']
        ax.set_title(f'True: {label_names[true_label]}\nPred: {label_names[pred_label]} (p={prob:.3f})',
                    fontsize=10)
        ax.axis('off')

    # Hide unused axes
    for j in range(n_images, len(axes)):
        axes[j].axis('off')

    plt.suptitle(f'{model_name} - Misclassified Test Images', fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved misclassified grid: {output_path}")


def run_evaluation(model_name: str, model_path: str, data_root: Path,
                  leakage_path: Path, history_path: Path,
                  output_dir: Path, figures_dir: Path) -> Dict:
    """
    Run full evaluation for a model on valid and test sets.

    Returns:
        Dictionary with all metrics for valid and test splits
    """
    print(f"\n=== Evaluating {model_name} ===")

    # Load model
    model = load_model_compat(model_path)
    print(f"Loaded model: {model.count_params():,} params")

    # Get file paths and labels for valid and test
    valid_paths, valid_labels = get_file_paths_and_labels(data_root, 'valid')
    test_paths, test_labels = get_file_paths_and_labels(data_root, 'test')

    # Get datasets (no shuffle, no augment)
    from data_loader import get_datasets
    _, valid_ds, test_ds = get_datasets()

    # Load leakage info for clean subset
    with open(leakage_path, 'r') as f:
        leakage = json.load(f)

    # Test images with near-duplicate in train
    # Use the correct key from leakage_lists.json and normalize paths to last 3 parts (split/class/filename)
    leaked_test_paths = set()
    for item in leakage.get('test_images_with_near_dupe_in_train', []):
        path = Path(item['test_image'])
        # Normalize to posix string with last 3 parts: split/class/filename
        normalized = '/'.join(path.parts[-3:])
        leaked_test_paths.add(normalized)

    # Normalize test_paths the same way and find clean indices
    clean_test_indices = []
    for i, p in enumerate(test_paths):
        path = Path(p)
        normalized = '/'.join(path.parts[-3:])
        if normalized not in leaked_test_paths:
            clean_test_indices.append(i)

    print(f"  Test images: {len(test_paths)}, Leaked matched: {len(test_paths) - len(clean_test_indices)}, Clean subset: {len(clean_test_indices)}")

    # Load history for training info
    with open(history_path, 'r') as f:
        history = json.load(f)
    epochs_run = history.get('epochs_run', 0)
    training_time = history.get('training_time_seconds', 0)

    # File size
    file_size_mb = Path(model_path).stat().st_size / (1024 * 1024)

    # Inference time
    inf_time_ms = measure_inference_time(model)
    print(f"  Inference time: {inf_time_ms:.2f} ms/image")

    # Evaluate on VALID
    print(f"  Evaluating on VALID ({len(valid_labels)} images)...")
    valid_metrics = evaluate_model_on_dataset(model, valid_ds, valid_paths, valid_labels)

    # Evaluate on TEST
    print(f"  Evaluating on TEST ({len(test_labels)} images)...")
    test_metrics = evaluate_model_on_dataset(model, test_ds, test_paths, test_labels)

    # Compute ROC curve for test
    fpr, tpr, _ = roc_curve(test_labels, test_metrics['probabilities'])
    test_metrics['fpr'] = fpr.tolist()
    test_metrics['tpr'] = tpr.tolist()

    # Evaluate on CLEAN TEST subset
    if clean_test_indices:
        clean_probs = np.array(test_metrics['probabilities'])[clean_test_indices]
        clean_labels = test_labels[clean_test_indices]
        clean_preds = (clean_probs >= 0.5).astype(int)

        clean_acc = accuracy_score(clean_labels, clean_preds)
        clean_recall = recall_score(clean_labels, clean_preds, pos_label=1, zero_division=0)
        clean_correct = int(clean_acc * len(clean_labels))
        clean_acc_ci = wilson_ci(clean_correct, len(clean_labels))

        tp = int(clean_recall * clean_labels.sum()) if clean_labels.sum() > 0 else 0
        clean_recall_ci = wilson_ci(tp, int(clean_labels.sum())) if clean_labels.sum() > 0 else (0.0, 1.0)

        test_metrics['clean_subset'] = {
            'n_images': len(clean_test_indices),
            'accuracy': float(clean_acc),
            'drone_recall': float(clean_recall),
            'accuracy_ci': clean_acc_ci,
            'drone_recall_ci': clean_recall_ci,
        }
        print(f"  Clean test: acc={clean_acc:.4f}, drone_recall={clean_recall:.4f}")

    # Save per-image TEST predictions
    pred_csv = output_dir / f'predictions_{model_name}.csv'
    save_predictions_csv(test_paths, test_labels, np.array(test_metrics['probabilities']), str(pred_csv))
    print(f"  Saved predictions: {pred_csv}")

    # Plot confusion matrix (test)
    cm_path = figures_dir / f'confusion_matrix_{model_name}_test.png'
    plot_confusion_matrix(np.array(test_metrics['confusion_matrix']), model_name, 'test', str(cm_path))
    print(f"  Saved confusion matrix: {cm_path}")

    # Plot misclassified grid (test)
    misc_path = figures_dir / f'misclassified_{model_name}_test.png'
    plot_misclassified_grid(model_name, test_paths, test_labels,
                           np.array(test_metrics['probabilities']), str(misc_path))

    return {
        'model_name': model_name,
        'total_params': model.count_params(),
        'file_size_mb': file_size_mb,
        'epochs_run': epochs_run,
        'training_time_seconds': training_time,
        'inference_time_ms': inf_time_ms,
        'valid': valid_metrics,
        'test': test_metrics,
    }


def generate_comparison_csv(all_results: List[Dict], output_path: str):
    """Generate comparison CSV with one row per model and split."""
    import csv
    rows = []
    for result in all_results:
        for split in ['valid', 'test']:
            m = result[split]
            row = {
                'model': result['model_name'],
                'split': split,
                'total_params': result['total_params'],
                'file_size_mb': result['file_size_mb'],
                'epochs_run': result['epochs_run'],
                'training_time_seconds': result['training_time_seconds'],
                'inference_time_ms': result['inference_time_ms'],
                'accuracy': m['accuracy'],
                'accuracy_ci_lower': m['accuracy_ci'][0],
                'accuracy_ci_upper': m['accuracy_ci'][1],
                'drone_precision': m['drone_precision'],
                'drone_recall': m['drone_recall'],
                'drone_recall_ci_lower': m['drone_recall_ci'][0],
                'drone_recall_ci_upper': m['drone_recall_ci'][1],
                'drone_f1': m['drone_f1'],
                'bird_recall': m['bird_recall'],
                'auc': m['auc'],
                'tn': m['confusion_matrix'][0][0],
                'fp': m['confusion_matrix'][0][1],
                'fn': m['confusion_matrix'][1][0],
                'tp': m['confusion_matrix'][1][1],
            }
            # Add clean subset if available
            if split == 'test' and 'clean_subset' in m:
                cs = m['clean_subset']
                row['clean_n_images'] = cs['n_images']
                row['clean_accuracy'] = cs['accuracy']
                row['clean_drone_recall'] = cs['drone_recall']
                row['clean_accuracy_ci_lower'] = cs['accuracy_ci'][0]
                row['clean_accuracy_ci_upper'] = cs['accuracy_ci'][1]
                row['clean_drone_recall_ci_lower'] = cs['drone_recall_ci'][0]
                row['clean_drone_recall_ci_upper'] = cs['drone_recall_ci'][1]
            else:
                # Add empty fields for consistency
                row['clean_n_images'] = ''
                row['clean_accuracy'] = ''
                row['clean_drone_recall'] = ''
                row['clean_accuracy_ci_lower'] = ''
                row['clean_accuracy_ci_upper'] = ''
                row['clean_drone_recall_ci_lower'] = ''
                row['clean_drone_recall_ci_upper'] = ''
            rows.append(row)

    # Write CSV - collect all possible fieldnames
    fieldnames = set()
    for row in rows:
        fieldnames.update(row.keys())
    fieldnames = sorted(fieldnames)

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved comparison CSV: {output_path}")


def print_summary_table(all_results: List[Dict]):
    """Print compact summary table."""
    print("\n" + "="*120)
    print("SUMMARY TABLE")
    print("="*120)
    print(f"{'Model':<18} {'Split':<6} {'Acc':<7} {'Acc_CI':<15} {'Drone_P':<8} {'Drone_R':<8} {'Drone_R_CI':<15} {'Drone_F1':<8} {'Bird_R':<8} {'AUC':<6} {'Params':<10} {'Size':<6} {'Inf_ms':<7}")
    print("-"*120)

    for result in all_results:
        for split in ['valid', 'test']:
            m = result[split]
            acc_ci = f"[{m['accuracy_ci'][0]:.3f},{m['accuracy_ci'][1]:.3f}]"
            rec_ci = f"[{m['drone_recall_ci'][0]:.3f},{m['drone_recall_ci'][1]:.3f}]"
            print(f"{result['model_name']:<18} {split:<6} {m['accuracy']:.4f}   {acc_ci:<15} "
                  f"{m['drone_precision']:.4f}   {m['drone_recall']:.4f}   {rec_ci:<15} "
                  f"{m['drone_f1']:.4f}   {m['bird_recall']:.4f}   {m['auc']:.4f}   "
                  f"{result['total_params']:<10,} {result['file_size_mb']:.1f}MB  {result['inference_time_ms']:.1f}")

            # Print clean subset for test
            if split == 'test' and 'clean_subset' in m:
                cs = m['clean_subset']
                print(f"{'':<18} {'clean':<6} {cs['accuracy']:.4f}   "
                      f"[{cs['accuracy_ci'][0]:.3f},{cs['accuracy_ci'][1]:.3f}]   "
                      f"{'':<8} {cs['drone_recall']:.4f}   "
                      f"[{cs['drone_recall_ci'][0]:.3f},{cs['drone_recall_ci'][1]:.3f}]   "
                      f"{'':<8} {'':<8} {'':<6} {'':<10} {'':<6} {'':<7}")


if __name__ == '__main__':
    # Configuration
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_ROOT = PROJECT_ROOT / 'classification_dataset'
    LEAKAGE_PATH = PROJECT_ROOT / 'reports' / 'leakage_lists.json'
    OUTPUT_DIR = PROJECT_ROOT / 'reports'
    FIGURES_DIR = PROJECT_ROOT / 'reports' / 'figures'

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Models to evaluate
    models = [
        ('custom_cnn', 'models/custom_cnn_best.keras', 'reports/custom_cnn_history.json'),
        ('mobilenetv2', 'models/mobilenetv2_best.keras', 'reports/mobilenetv2_history.json'),
        ('efficientnetb0', 'models/efficientnetb0_best.keras', 'reports/efficientnetb0_history.json'),
    ]

    all_results = []
    for name, model_path, history_path in models:
        result = run_evaluation(name, model_path, DATA_ROOT, LEAKAGE_PATH,
                               Path(history_path), OUTPUT_DIR, FIGURES_DIR)
        all_results.append(result)

    # Generate comparison CSV
    generate_comparison_csv(all_results, str(OUTPUT_DIR / 'comparison.csv'))

    # Save full metrics JSON
    metrics_json = {
        'models': all_results,
    }
    with open(OUTPUT_DIR / 'metrics.json', 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print(f"\nSaved metrics.json: {OUTPUT_DIR / 'metrics.json'}")

    # Plot ROC curves
    roc_data = {}
    for result in all_results:
        roc_data[result['model_name']] = result
    plot_roc_curves(roc_data, str(FIGURES_DIR / 'roc_curves_test.png'))
    print(f"Saved ROC curves: {FIGURES_DIR / 'roc_curves_test.png'}")

    # Print summary
    print_summary_table(all_results)