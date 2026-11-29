"""Measure CPU inference time for all three classifiers."""
import os
import time
import json
import numpy as np
import tensorflow as tf
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.config.set_visible_devices([], 'GPU')  # Force CPU

def load_and_preprocess(image_path, target_size=(224, 224)):
    """Load and preprocess a single image to 0-255 RGB, resized to 224x224."""
    img = tf.io.read_file(str(image_path))
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, target_size)
    img = tf.cast(img, tf.uint8)  # Keep as 0-255
    return img

def measure_model(model_path, test_images, warmup=5, runs=100):
    """Measure inference time for a model on test images."""
    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)

    # Warmup
    print(f"  Warming up ({warmup} runs)...")
    for i in range(min(warmup, len(test_images))):
        img = load_and_preprocess(test_images[i])
        img = tf.expand_dims(img, 0)
        _ = model(img, training=False)

    # Timed runs
    print(f"  Running {runs} timed inferences...")
    times = []
    for i in range(runs):
        img_path = test_images[i % len(test_images)]
        img = load_and_preprocess(img_path)
        img = tf.expand_dims(img, 0)

        start = time.perf_counter()
        _ = model(img, training=False)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    median_ms = np.median(times)
    mean_ms = np.mean(times)
    std_ms = np.std(times)

    print(f"  Median: {median_ms:.2f} ms, Mean: {mean_ms:.2f} ms, Std: {std_ms:.2f} ms")
    return median_ms, mean_ms, std_ms

def main():
    # Get test images (100 total, balanced if possible)
    bird_dir = Path("classification_dataset/test/bird")
    drone_dir = Path("classification_dataset/test/drone")

    bird_images = list(bird_dir.glob("*.jpg")) + list(bird_dir.glob("*.png"))
    drone_images = list(drone_dir.glob("*.jpg")) + list(drone_dir.glob("*.png"))

    # Use first 50 from each class = 100 images
    test_images = bird_images[:50] + drone_images[:50]
    print(f"Total test images: {len(test_images)}")

    models = {
        "custom_cnn": "models/custom_cnn_best_compat.keras",
        "mobilenetv2": "models/mobilenetv2_best_compat.keras",
        "efficientnetb0": "models/efficientnetb0_best_compat.keras",
    }

    results = {}
    for name, path in models.items():
        print(f"\n=== {name} ===")
        median, mean, std = measure_model(path, test_images)
        results[name] = {"median_ms": median, "mean_ms": mean, "std_ms": std}

    # Print summary
    print("\n=== SUMMARY ===")
    for name, metrics in results.items():
        print(f"{name}: median={metrics['median_ms']:.2f} ms, mean={metrics['mean_ms']:.2f} ms")

    # Save results
    with open("reports/inference_timings.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to reports/inference_timings.json")

if __name__ == "__main__":
    main()