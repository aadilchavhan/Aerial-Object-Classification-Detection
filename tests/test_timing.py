"""
Time per image on this CPU for detection.
"""
from src.detect import detect_image, load_detector
from pathlib import Path
import time


def test_timing():
    """Test detection timing on sample images."""
    # Warm up
    model = load_detector()
    _ = detect_image("app/sample_images/det_drone.jpg")

    # Time detection on 4 sample images
    sample_dir = Path('app/sample_images')
    det_images = [
        'det_birds_multi.jpg',
        'det_drone.jpg',
        'det_bird_small.jpg',
        'det_background.jpg'
    ]

    times = []
    for img_name in det_images:
        img_path = sample_dir / img_name
        start = time.time()
        result = detect_image(img_path)
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"{img_name}: {elapsed:.3f}s ({len(result['detections'])} detections)")

    avg_time = sum(times) / len(times)
    print(f"\nAverage time per image: {avg_time:.3f}s")
    print(f"Min: {min(times):.3f}s, Max: {max(times):.3f}s")

    # Should be around 95ms per image (0.095s)
    assert avg_time < 5.0, f"Average time {avg_time:.3f}s too high"
    print("test_timing PASSED")


if __name__ == "__main__":
    test_timing()