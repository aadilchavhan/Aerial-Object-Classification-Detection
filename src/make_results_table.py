"""Create reports/comparison_table.csv and print summary of metrics."""
import csv
import json
from pathlib import Path

def main():
    # Load metrics from reports/metrics.json if it exists, or use comparison.csv
    # Let's read reports/comparison.csv and reports/inference_timings.json
    timings_path = Path("reports/inference_timings.json")
    timings = {}
    if timings_path.exists():
        with open(timings_path) as f:
            timings = json.load(f)

    print("Inference Timings loaded:", timings)

    # Read comparison.csv
    csv_path = Path("reports/comparison.csv")
    rows = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row['model']:
                continue
            model_name = row['model']
            if model_name in timings:
                row['inference_ms_per_image'] = str(timings[model_name]['median_ms'])
            rows.append(row)

    print(f"Loaded {len(rows)} models from comparison.csv")
    for r in rows:
        print(f"Model: {r['model']}, Val Acc: {r['val_accuracy']}, Val Recall: {r['val_drone_recall']}, Test Acc: {r['test_accuracy']}, Test Recall: {r['test_drone_recall']}, Inference (ms): {r['inference_ms_per_image']}")

if __name__ == "__main__":
    main()
