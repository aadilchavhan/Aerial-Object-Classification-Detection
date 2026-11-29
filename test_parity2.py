"""
Debug parity test - check box coordinates more carefully.
"""
from src.detect import detect_image, load_detector, _prepare_image, _resize_if_needed
from pathlib import Path
import numpy as np
from PIL import Image

sample_dir = Path('app/sample_images')
img_name = 'det_birds_multi.jpg'
img_path = sample_dir / img_name

model = load_detector()

# Our detect_image function
result = detect_image(img_path, conf=0.35, imgsz=640, iou=0.7)

# Direct YOLO predict
img = Image.open(img_path)
print(f"Original image size: {img.size}")

# Check what happens in _prepare_image
prepared_img = _prepare_image(img_path)
print(f"Prepared image size: {prepared_img.size}")

# Check resize
resized_img = _resize_if_needed(prepared_img, max_dim=4000)
print(f"Resized image size: {resized_img.size}")

# Direct YOLO on original
results = model.predict(source=img, conf=0.35, imgsz=640, iou=0.7, verbose=False)
r = results[0]

if r.boxes is not None and len(r.boxes) > 0:
    boxes = r.boxes.xyxy.cpu().numpy()
    print(f"Direct YOLO boxes (original): {boxes}")

# Direct YOLO on prepared
results2 = model.predict(source=prepared_img, conf=0.35, imgsz=640, iou=0.7, verbose=False)
r2 = results2[0]
if r2.boxes is not None and len(r2.boxes) > 0:
    boxes2 = r2.boxes.xyxy.cpu().numpy()
    print(f"Direct YOLO boxes (prepared): {boxes2}")

# Our result
print(f"Our result boxes: {[d['box'] for d in result['detections']]}")

# Check what happens if we pass the prepared image to detect_image
result2 = detect_image(prepared_img, conf=0.35, imgsz=640, iou=0.7)
print(f"Our result (prepared img): {[d['box'] for d in result2['detections']]}")