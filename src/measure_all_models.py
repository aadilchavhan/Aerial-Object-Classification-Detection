"""
Measure inference times for all three classifier models (custom CNN, MobileNetV2, EfficientNetB0)
Batch size 1, 5 warm-up calls, 100 timed calls on 100 TEST images.
Runs each model 3 times with 30-second pause between runs.
"""
import sys
from pathlib import Path
import time
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import platform
from PIL import Image
import tensorflow as tf

from predict import load_best_model
from config import IMG_SIZE

MODELS_DIR = Path(__file__).parent.parent / "models"
TEST_DIR = Path(__file__).parent.parent / "classification_dataset" / "test"

MODEL_FILES = {
    "custom_cnn": "custom_cnn_best_compat.keras",
    "mobilenetv2": "mobilenetv2_best_compat.keras",
    "efficientnetb0": "efficientnetb0_best_compat.keras",
}

def get_test_images():
    """Get 100 test images from both bird and drone folders."""
    bird_dir = TEST_DIR / "bird"
    drone_dir = TEST_DIR / "drone"

    images = []
    for d in [bird_dir, drone_dir]:
        if d.exists():
            for f in d.glob("*.jpg"):
                images.append(str(f))
                if len(images) >= 100:
                    break
        if len(images) >= 100:
            break

    return images[:100]


def measure_model(model_path, images, warmup=5, runs=100):
    """Measure inference time for a single model."""
    model = tf.keras.models.load_model(model_path)

    # Warmup
    for i in range(min(warmup, len(images))):
        img = Image.open(images[i]).convert('RGB')
        img = img.resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32)[None, ...]
        _ = model.predict(arr, verbose=0)

    # Timed runs
    times = []
    for i in range(runs):
        idx = i % len(images)
        img = Image.open(images[idx]).convert('RGB')
        img = img.resize(IMG_SIZE)
        arr = np.array(img, dtype=np.float32)[None, ...]

        start = time.perf_counter()
        _ = model.predict(arr, verbose=0)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    return np.array(times)


def main():
    print("=" * 70)
    print("CPU INFERENCE TIMING - ALL THREE CLASSIFIER MODELS")
    print("=" * 70)
    print(f"CPU: {platform.processor()}")
    print(f"Platform: {platform.platform()}")
    print()

    # Get test images
    images = get_test_images()
    print(f"Found {len(images)} test images")
    if len(images) == 0:
        print("ERROR: No test images found!")
        return

    all_results = {}

    for model_name, model_file in MODEL_FILES.items():
        model_path = MODELS_DIR / model_file
        print(f"\n{'='*70}")
        print(f"MODEL: {model_name} ({model_file})")
        print(f"{'='*70}")

        run_results = []
        for run_idx in range(3):
            print(f"\n--- Run {run_idx + 1}/3 ---")
            times = measure_model(model_path, images)
            median_ms = float(np.median(times))
            mean_ms = float(np.mean(times))
            std_ms = float(np.std(times))
            min_ms = float(np.min(times))
            max_ms = float(np.max(times))

            run_results.append({
                "run": run_idx + 1,
                "median": median_ms,
                "mean": mean_ms,
                "std": std_ms,
                "min": min_ms,
                "max": max_ms,
            })

            print(f"  Median: {median_ms:.2f} ms")
            print(f"  Mean:   {mean_ms:.2f} ms")
            print(f"  Std:    {std_ms:.2f} ms")
            print(f"  Min:    {min_ms:.2f} ms")
            print(f"  Max:    {max_ms:.2f} ms")

            # 30-second pause between runs (not after last run)
            if run_idx < 2:
                print("  Waiting 30 seconds...")
                time.sleep(30)

        all_results[model_name] = run_results

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY - MEDIAN OF 3 RUNS (median ms/image)")
    print("=" * 70)
    for model_name, runs in all_results.items():
        medians = [r["median"] for r in runs]
        print(f"\n{model_name}:")
        print(f"  Run 1: {runs[0]['median']:.2f} ms")
        print(f"  Run 2: {runs[1]['median']:.2f} ms")
        print(f"  Run 3: {runs[2]['median']:.2f} ms")
        print(f"  Min-Max range: {min(medians):.2f} - {max(medians):.2f} ms")
        print(f"  Median of medians: {np.median(medians):.2f} ms")

    # Save results
    output = {
        "cpu": platform.processor(),
        "platform": platform.platform(),
        "test_images_used": len(images),
        "warmup": 5,
        "timed_runs": 100,
        "batch_size": 1,
        "results": all_results
    }

    out_path = Path(__file__).parent.parent / "reports" / "inference_timings_detailed.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nDetailed results saved to: {out_path}")

    return output


if __name__ == "__main__":
    main()