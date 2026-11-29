"""
Measure inference times for both classifier and YOLO detector.
Batch size 1, 5 warm-up calls, 100 timed calls on 100 TEST images.
"""
import sys
from pathlib import Path
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import platform
from PIL import Image
import tensorflow as tf

from predict import load_best_model
from detect import load_detector, detect_image

MODELS_DIR = Path(__file__).parent.parent / "models"
TEST_DIR = Path(__file__).parent.parent / "classification_dataset" / "test"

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

def measure_classifier(images, warmup=5, runs=100):
    """Measure classifier inference time."""
    model = load_best_model()

    # Warmup
    print(f"Warming up classifier ({warmup} runs)...")
    for i in range(min(warmup, len(images))):
        img = Image.open(images[i]).convert('RGB')
        img = img.resize((224, 224))
        arr = np.array(img, dtype=np.float32)[None, ...]  # (1, 224, 224, 3)
        _ = model.predict(arr, verbose=0)

    # Timed runs
    print(f"Running {runs} timed inference calls...")
    times = []
    for i in range(runs):
        idx = i % len(images)
        img = Image.open(images[idx]).convert('RGB')
        img = img.resize((224, 224))
        arr = np.array(img, dtype=np.float32)[None, ...]

        start = time.perf_counter()
        _ = model.predict(arr, verbose=0)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    return np.array(times)

def measure_yolo(images, warmup=5, runs=100):
    """Measure YOLO detector inference time."""
    detector = load_detector()

    # Warmup
    print(f"Warming up YOLO detector ({warmup} runs)...")
    for i in range(min(warmup, len(images))):
        _ = detector.predict(source=images[i], conf=0.25, verbose=False, imgsz=640)

    # Timed runs
    print(f"Running {runs} timed inference calls...")
    times = []
    for i in range(runs):
        idx = i % len(images)
        start = time.perf_counter()
        _ = detector.predict(source=images[idx], conf=0.25, verbose=False, imgsz=640)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms

    return np.array(times)

def main():
    print("=" * 60)
    print("INFERENCE TIME MEASUREMENT")
    print("=" * 60)
    print(f"CPU: {platform.processor()}")
    print(f"Platform: {platform.platform()}")
    print()

    # Get test images
    images = get_test_images()
    print(f"Found {len(images)} test images")
    if len(images) == 0:
        print("ERROR: No test images found!")
        return

    # Measure classifier
    print("\n--- CLASSIFIER (models/best_classifier.keras) ---")
    cls_times = measure_classifier(images)
    print(f"Mean: {cls_times.mean():.2f} ms")
    print(f"Median: {np.median(cls_times):.2f} ms")
    print(f"Std:  {cls_times.std():.2f} ms")
    print(f"Min:  {cls_times.min():.2f} ms")
    print(f"Max:  {cls_times.max():.2f} ms")

    # Measure YOLO
    print("\n--- YOLO DETECTOR (models/best_detector.pt) at imgsz=640 ---")
    yolo_times = measure_yolo(images)
    print(f"Mean: {yolo_times.mean():.2f} ms")
    print(f"Median: {np.median(yolo_times):.2f} ms")
    print(f"Std:  {yolo_times.std():.2f} ms")
    print(f"Min:  {yolo_times.min():.2f} ms")
    print(f"Max:  {yolo_times.max():.2f} ms")

    print("\n" + "=" * 60)
    print("SUMMARY (median ms per image, batch size 1, laptop CPU, no other load)")
    print("=" * 60)
    print(f"Classifier (MobileNetV2): {np.median(cls_times):.2f} ms")
    print(f"YOLO Detector:            {np.median(yolo_times):.2f} ms")

    return {
        'classifier_median': float(np.median(cls_times)),
        'classifier_mean': float(cls_times.mean()),
        'yolo_median': float(np.median(yolo_times)),
        'yolo_mean': float(yolo_times.mean()),
        'cpu': platform.processor()
    }

if __name__ == "__main__":
    results = main()