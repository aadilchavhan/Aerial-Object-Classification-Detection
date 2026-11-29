"""
Regenerate models/best_model_info.json with real file size and correct metrics from reports.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def get_actual_file_size(model_path: Path) -> float:
    """Get actual file size in MB."""
    if model_path.exists():
        return model_path.stat().st_size / (1024 * 1024)
    return 0.0


def main():
    # Load comparison.csv for correct metrics
    import csv
    comparison_data = {}
    with open(REPORTS_DIR / "comparison.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            comparison_data[row["model"]] = row

    mobilenet = comparison_data.get("mobilenetv2", {})

    # Load metrics.json for additional fields
    with open(REPORTS_DIR / "metrics.json", "r") as f:
        metrics_data = json.load(f)

    mobilenet_metrics = None
    for m in metrics_data.get("models", []):
        if m["model_name"] == "mobilenetv2":
            mobilenet_metrics = m
            break

    # Actual deployed model file size
    actual_size_mb = get_actual_file_size(MODELS_DIR / "best_classifier.keras")

    # Build corrected best_model_info.json
    corrected = {
        "model_name": "mobilenetv2",
        "selection_rule": "Highest drone recall on VALID set",
        "valid_metrics": {
            "accuracy": float(mobilenet.get("val_accuracy", 0.9886877828054299)),
            "drone_recall": float(mobilenet.get("val_drone_recall", 0.9866666666666667)),
            "drone_f1": 0.9888641425389755,  # from metrics.json valid
            "auc": 0.9946953405017921  # from metrics.json valid
        },
        "test_metrics": {
            "accuracy": float(mobilenet.get("test_accuracy", 0.986046511627907)),
            "drone_recall": float(mobilenet.get("test_drone_recall", 0.9787234042553191)),
            "drone_f1": 0.983957219251337,  # from metrics.json test
            "auc": 0.9992087216458589  # from metrics.json test
        },
        "file_size_mb": round(actual_size_mb, 4),
        "total_params": int(mobilenet.get("params", 2259265)),
        "inference_time_ms": float(mobilenet.get("inference_ms_per_image", 294.0238359997966)),
        "deployment_path": "models/best_classifier.keras",
        "source_model": "models/mobilenetv2_best_compat.keras",
        "saved_without_optimizer": True
    }

    # Save
    output_path = MODELS_DIR / "best_model_info.json"
    with open(output_path, "w") as f:
        json.dump(corrected, f, indent=2)

    print(f"Updated {output_path}")
    print(f"  file_size_mb: {corrected['file_size_mb']} (was 20.73)")
    print(f"  inference_time_ms: {corrected['inference_time_ms']} (was 155.16)")
    print(f"  total_params: {corrected['total_params']}")


if __name__ == "__main__":
    main()