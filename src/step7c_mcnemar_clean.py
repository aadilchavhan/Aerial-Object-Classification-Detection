"""
STEP 7c: McNemar tests on TEST set, clean subset metrics for all 3 models,
fix deployment file size, update best_model_info.json
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def wilson_ci(successes, trials, confidence=0.95):
    """Wilson score interval for binomial proportion."""
    if trials == 0:
        return (0.0, 0.0)
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def exact_binomial_pvalue(b, c):
    """Exact two-sided binomial p-value for McNemar test (discordant pairs b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    # Probability of observing b or fewer successes (or c or fewer) under null p=0.5
    # Two-sided: sum of probabilities <= min(b,c) * 2
    k = min(b, c)
    p_val = 0.0
    for i in range(k + 1):
        p_val += math.comb(n, i) * (0.5 ** n)
    return 2 * p_val


def normalized_path(path):
    """Get last 3 path parts for alignment."""
    parts = Path(path).parts
    return os.path.join(*parts[-3:])


def load_predictions(csv_path):
    """Load predictions CSV and return dict keyed by normalized path."""
    df = pd.read_csv(csv_path)
    df['norm_path'] = df['path'].apply(normalized_path)
    # Return dict: norm_path -> (true_label, predicted_label, probability)
    return dict(zip(df['norm_path'], zip(df['true_label'], df['predicted_label'], df['probability'])))


def mcnemar_pair(preds_a, preds_b, name_a, name_b):
    """Compute McNemar test for two models on aligned predictions."""
    common_keys = sorted(set(preds_a.keys()) & set(preds_b.keys()))
    print(f"  Common samples: {len(common_keys)}")

    b = 0  # A correct, B wrong
    c = 0  # A wrong, B correct

    for key in common_keys:
        true_label, pred_a, _ = preds_a[key]
        _, pred_b, _ = preds_b[key]

        a_correct = (pred_a == true_label)
        b_correct = (pred_b == true_label)

        if a_correct and not b_correct:
            b += 1
        elif not a_correct and b_correct:
            c += 1

    discordant = b + c
    p_value = exact_binomial_pvalue(b, c)

    return {
        'model_a': name_a,
        'model_b': name_b,
        'b': b,
        'c': c,
        'discordant_total': discordant,
        'p_value': p_value,
        'significant': p_value < 0.05
    }


def clean_test_metrics(preds, leaked_norm_paths):
    """Compute metrics on clean test subset (excluding leaked images)."""
    clean_keys = [k for k in preds.keys() if k not in leaked_norm_paths]

    total = len(clean_keys)
    correct = sum(1 for k in clean_keys if preds[k][1] == preds[k][0])
    accuracy = correct / total if total > 0 else 0

    # Drone recall on clean subset
    drone_keys = [k for k in clean_keys if preds[k][0] == 1]
    drone_total = len(drone_keys)
    drone_correct = sum(1 for k in drone_keys if preds[k][1] == 1)
    drone_recall = drone_correct / drone_total if drone_total > 0 else 0

    acc_ci = wilson_ci(correct, total)
    recall_ci = wilson_ci(drone_correct, drone_total)

    # How many leaked images each model got wrong
    leaked_wrong = sum(1 for k in leaked_norm_paths if k in preds and preds[k][1] != preds[k][0])

    return {
        'clean_total': total,
        'clean_accuracy': accuracy,
        'clean_accuracy_ci': acc_ci,
        'clean_drone_total': drone_total,
        'clean_drone_recall': drone_recall,
        'clean_drone_recall_ci': recall_ci,
        'leaked_wrong': leaked_wrong,
        'leaked_total': len(leaked_norm_paths)
    }


def main():
    # Load predictions for all 3 models
    print("Loading predictions...")
    preds_custom = load_predictions("reports/predictions_custom_cnn.csv")
    preds_mobilenet = load_predictions("reports/predictions_mobilenetv2.csv")
    preds_efficientnet = load_predictions("reports/predictions_efficientnetb0.csv")

    # Load leaked test images (normalized paths)
    with open("reports/leakage_lists.json", "r") as f:
        leakage = json.load(f)

    leaked_test = leakage["test_images_with_near_dupe_in_train"]
    leaked_norm_paths = set(normalized_path(item["test_image"]) for item in leaked_test)
    print(f"Leaked test images (distinct): {len(leaked_norm_paths)}")
    for p in sorted(leaked_norm_paths):
        print(f"  {p}")

    # 1. McNemar tests on TEST set (all samples)
    print("\n=== McNemar Tests on TEST set ===")
    pairs = [
        (preds_custom, preds_mobilenet, "custom_cnn", "mobilenetv2"),
        (preds_custom, preds_efficientnet, "custom_cnn", "efficientnetb0"),
        (preds_mobilenet, preds_efficientnet, "mobilenetv2", "efficientnetb0"),
    ]

    mcnemar_results = []
    for preds_a, preds_b, name_a, name_b in pairs:
        print(f"\n{name_a} vs {name_b}:")
        result = mcnemar_pair(preds_a, preds_b, name_a, name_b)
        mcnemar_results.append(result)
        print(f"  b={result['b']}, c={result['c']}, discordant={result['discordant_total']}, p={result['p_value']:.6f}")

    # Save McNemar results
    with open("reports/mcnemar.json", "w") as f:
        json.dump(mcnemar_results, f, indent=2)
    print("\nSaved reports/mcnemar.json")

    # 2. Clean test metrics for all 3 models
    print("\n=== Clean Test Subset Metrics ===")
    models = {
        "custom_cnn": preds_custom,
        "mobilenetv2": preds_mobilenet,
        "efficientnetb0": preds_efficientnet,
    }

    clean_results = {}
    for name, preds in models.items():
        metrics = clean_test_metrics(preds, leaked_norm_paths)
        clean_results[name] = metrics
        print(f"\n{name}:")
        print(f"  Clean total: {metrics['clean_total']}")
        print(f"  Clean accuracy: {metrics['clean_accuracy']:.4f} (95% CI: [{metrics['clean_accuracy_ci'][0]:.4f}, {metrics['clean_accuracy_ci'][1]:.4f}])")
        print(f"  Clean drone recall: {metrics['clean_drone_recall']:.4f} (95% CI: [{metrics['clean_drone_recall_ci'][0]:.4f}, {metrics['clean_drone_recall_ci'][1]:.4f}])")
        print(f"  Leaked images wrong: {metrics['leaked_wrong']}/{metrics['leaked_total']}")

    # Also compute full TEST Wilson CIs for EfficientNetB0 (was missing)
    print("\n=== Full TEST Wilson CIs for EfficientNetB0 ===")
    en_keys = list(preds_efficientnet.keys())
    en_total = len(en_keys)
    en_correct = sum(1 for k in en_keys if preds_efficientnet[k][1] == preds_efficientnet[k][0])
    en_acc = en_correct / en_total
    en_drone_keys = [k for k in en_keys if preds_efficientnet[k][0] == 1]
    en_drone_total = len(en_drone_keys)
    en_drone_correct = sum(1 for k in en_drone_keys if preds_efficientnet[k][1] == 1)
    en_drone_recall = en_drone_correct / en_drone_total if en_drone_total > 0 else 0
    en_acc_ci = wilson_ci(en_correct, en_total)
    en_recall_ci = wilson_ci(en_drone_correct, en_drone_total)
    print(f"  Test accuracy: {en_acc:.4f} (95% CI: [{en_acc_ci[0]:.4f}, {en_acc_ci[1]:.4f}])")
    print(f"  Test drone recall: {en_drone_recall:.4f} (95% CI: [{en_recall_ci[0]:.4f}, {en_recall_ci[1]:.4f}])")

    # 3. Fix deployment file size - reload mobilenetv2_best_compat.keras with compile=False and save again
    print("\n=== Fixing deployment file size ===")
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    model = load_model("models/mobilenetv2_best_compat.keras", compile=False)
    model.save("models/best_classifier.keras")

    # Check file size
    size_mb = os.path.getsize("models/best_classifier.keras") / (1024 * 1024)
    print(f"New best_classifier.keras size: {size_mb:.2f} MB")

    # 4. Reload in fresh process and verify VALID metrics unchanged
    print("\n=== Verifying VALID metrics in fresh process ===")
    verify_script = """
import json
import sys
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from pathlib import Path

# Load validation dataset
import sys
sys.path.insert(0, 'C:/aerial-v2/src')
from data_loader import get_datasets

valid_ds, _ = get_datasets()
model = load_model("models/best_classifier.keras", compile=False)

# Evaluate
results = model.evaluate(valid_ds, verbose=0, return_dict=True)
print(f"VALID accuracy: {results['accuracy']:.6f}")
print(f"VALID drone_recall: {results['recall']:.6f}")
print(f"VALID AUC: {results['auc']:.6f}")
"""
    result = subprocess.run(
        [r"C:\aerial-v2\venv\Scripts\python.exe", "-c", verify_script],
        capture_output=True, text=True, cwd=r"C:\aerial-v2"
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)

    # 5. Print best_model_info.json contents
    print("\n=== best_model_info.json ===")
    with open("models/best_model_info.json", "r") as f:
        info = json.load(f)
    print(json.dumps(info, indent=2))

    # 6. Prepare updated metrics.json and comparison.csv
    print("\n=== Preparing updated metrics.json and comparison.csv ===")
    with open("reports/metrics.json", "r") as f:
        metrics = json.load(f)

    # Build a flat dict keyed by model_name from the models list
    metrics_by_name = {}
    for m in metrics.get("models", []):
        metrics_by_name[m["model_name"]] = m

    # Add clean test metrics to metrics_by_name (will write back to models list)
    for name, cm in clean_results.items():
        if name in metrics_by_name:
            metrics_by_name[name]['test_clean'] = {
                'accuracy': cm['clean_accuracy'],
                'accuracy_ci': cm['clean_accuracy_ci'],
                'drone_recall': cm['clean_drone_recall'],
                'drone_recall_ci': cm['clean_drone_recall_ci'],
                'leaked_wrong': cm['leaked_wrong'],
                'leaked_total': cm['leaked_total']
            }

    # Add full TEST Wilson CIs for EfficientNetB0
    if 'efficientnetb0' in metrics_by_name:
        metrics_by_name['efficientnetb0']['test'] = {
            'accuracy': en_acc,
            'accuracy_ci': en_acc_ci,
            'drone_recall': en_drone_recall,
            'drone_recall_ci': en_recall_ci
        }

    # Write back to the models list in metrics
    metrics["models"] = list(metrics_by_name.values())
    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Updated reports/metrics.json")

    # Update comparison.csv using metrics_by_name
    rows = []
    for name in ["custom_cnn", "mobilenetv2", "efficientnetb0"]:
        m = metrics_by_name.get(name, {})
        rows.append({
            "model": name,
            "val_accuracy": m.get("valid", {}).get("accuracy", 0),
            "val_drone_recall": m.get("valid", {}).get("drone_recall", 0),
            "val_accuracy_ci_low": m.get("valid", {}).get("accuracy_ci", [0, 0])[0],
            "val_accuracy_ci_high": m.get("valid", {}).get("accuracy_ci", [0, 0])[1],
            "val_drone_recall_ci_low": m.get("valid", {}).get("drone_recall_ci", [0, 0])[0],
            "val_drone_recall_ci_high": m.get("valid", {}).get("drone_recall_ci", [0, 0])[1],
            "test_accuracy": m.get("test", {}).get("accuracy", 0),
            "test_drone_recall": m.get("test", {}).get("drone_recall", 0),
            "test_accuracy_ci_low": m.get("test", {}).get("accuracy_ci", [0, 0])[0],
            "test_accuracy_ci_high": m.get("test", {}).get("accuracy_ci", [0, 0])[1],
            "test_drone_recall_ci_low": m.get("test", {}).get("drone_recall_ci", [0, 0])[0],
            "test_drone_recall_ci_high": m.get("test", {}).get("drone_recall_ci", [0, 0])[1],
            "test_clean_accuracy": m.get("test_clean", {}).get("accuracy", 0),
            "test_clean_drone_recall": m.get("test_clean", {}).get("drone_recall", 0),
            "test_clean_accuracy_ci_low": m.get("test_clean", {}).get("accuracy_ci", [0, 0])[0],
            "test_clean_accuracy_ci_high": m.get("test_clean", {}).get("accuracy_ci", [0, 0])[1],
            "test_clean_drone_recall_ci_low": m.get("test_clean", {}).get("drone_recall_ci", [0, 0])[0],
            "test_clean_drone_recall_ci_high": m.get("test_clean", {}).get("drone_recall_ci", [0, 0])[1],
            "leaked_wrong": m.get("test_clean", {}).get("leaked_wrong", 0),
            "leaked_total": m.get("test_clean", {}).get("leaked_total", 0),
            "file_size_mb": m.get("file_size_mb", 0),
            "params": m.get("total_params", 0),
            "epochs_trained": m.get("epochs_run", 0),
            "training_time_min": m.get("training_time_seconds", 0) / 60,
            "inference_ms_per_image": m.get("inference_time_ms", 0),
        })

    df_comp = pd.DataFrame(rows)
    df_comp.to_csv("reports/comparison.csv", index=False)
    print("Updated reports/comparison.csv")

    # Print compact table
    print("\n=== FINAL COMPARISON TABLE ===")
    print(f"{'Model':<15} {'Val Acc':>8} {'Val DrRec':>10} {'Test Acc':>8} {'Test DrRec':>10} {'Clean Acc':>9} {'Clean DrRec':>11} {'Leaked Wrong':>12} {'Size MB':>7}")
    print("-" * 110)
    for r in rows:
        print(f"{r['model']:<15} {r['val_accuracy']:>8.4f} {r['val_drone_recall']:>10.4f} {r['test_accuracy']:>8.4f} {r['test_drone_recall']:>10.4f} {r['test_clean_accuracy']:>9.4f} {r['test_clean_drone_recall']:>11.4f} {r['leaked_wrong']:>4}/{r['leaked_total']:<4} {r['file_size_mb']:>7.2f}")

    print("\n=== Step 7c completed ===")


if __name__ == "__main__":
    main()