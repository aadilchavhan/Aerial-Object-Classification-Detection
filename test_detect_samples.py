from src.detect import detect_image
from pathlib import Path

sample_dir = Path('app/sample_images')
det_images = [
    'det_birds_multi.jpg',
    'det_drone.jpg',
    'det_bird_small.jpg',
    'det_background.jpg'
]

for img_name in det_images:
    img_path = sample_dir / img_name
    result = detect_image(img_path)
    print(f'{img_name}: counts={result["counts"]}, num_detections={len(result["detections"])}')
    for det in result['detections']:
        print(f'  {det["class"]}: conf={det["confidence"]:.4f}, box={det["box"]}')