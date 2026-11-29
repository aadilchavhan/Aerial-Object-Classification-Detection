"""
PARITY TEST: Compare detect_image boxes and confidences with direct YOLO predict.
"""
from src.detect import detect_image, load_detector
from pathlib import Path
import numpy as np


def test_parity():
    """Test that detect_image matches direct YOLO predict."""
    sample_dir = Path('app/sample_images')
    det_images = [
        'det_birds_multi.jpg',
        'det_drone.jpg',
        'det_bird_small.jpg',
        'det_background.jpg'
    ]

    model = load_detector()

    for img_name in det_images:
        img_path = sample_dir / img_name

        # Our detect_image function
        result = detect_image(img_path, conf=0.35, imgsz=640, iou=0.7)

        # Direct YOLO predict
        from PIL import Image
        img = Image.open(img_path)
        results = model.predict(source=img, conf=0.35, imgsz=640, iou=0.7, verbose=False)
        r = results[0]

        print(f"\n=== {img_name} ===")
        print(f"Our detect_image: {len(result['detections'])} detections")

        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            confidences = r.boxes.conf.cpu().numpy()
            class_names = model.names

            # Scale boxes to original image coordinates
            orig_w, orig_h = img.size
            print(f"Direct YOLO: {len(boxes)} detections")

            # Compare
            max_conf_diff = 0.0
            max_box_diff = 0.0

            for i, (box, cls_idx, conf_val) in enumerate(zip(boxes, classes, confidences)):
                if i < len(result['detections']):
                    our_det = result['detections'][i]
                    conf_diff = abs(our_det['confidence'] - float(conf_val))
                    box_diff = np.max(np.abs(np.array(our_det['box']) - box))
                    max_conf_diff = max(max_conf_diff, conf_diff)
                    max_box_diff = max(max_box_diff, box_diff)
                    print(f"  Det {i}: class={class_names[cls_idx]}, our_conf={our_det['confidence']:.6f}, yolo_conf={conf_val:.6f}, diff={conf_diff:.6f}")
                    print(f"    our_box={our_det['box']}, yolo_box={box.astype(int).tolist()}, diff={box_diff:.6f}")

            print(f"  MAX CONF DIFF: {max_conf_diff:.6f}")
            print(f"  MAX BOX DIFF: {max_box_diff:.6f}")
            assert max_conf_diff < 1e-3, f"Conf diff {max_conf_diff} >= 1e-3 for {img_name}"
            assert max_box_diff < 1e-3, f"Box diff {max_box_diff} >= 1e-3 for {img_name}"
            print(f"  PASS: True")
        else:
            print(f"Direct YOLO: 0 detections")
            assert len(result['detections']) == 0, f"Expected 0 detections for {img_name}"
            print(f"  PASS: True")

    print("\ntest_parity PASSED")


if __name__ == "__main__":
    test_parity()