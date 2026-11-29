"""
STEP 10b: Detection module for Bird vs Drone detection using YOLOv8.

Features:
- load_detector(): cached once, loads models/best_detector.pt (clear error if missing)
- detect_image(source, conf): accepts path, bytes, or PIL image
  - converts to RGB, handles RGBA, grayscale, tiny and huge images
  - returns dict with annotated RGB image, list of detections, and per-class counts
  - imgsz 640, iou default; class names from model.names ({0:'Bird',1:'drone'})
  - uses YOLO_CONF_DEFAULT, YOLO_CONF_MIN, YOLO_CONF_MAX from config
"""

import sys
from pathlib import Path
from typing import Union, List, Dict, Any, Optional
import numpy as np
from PIL import Image
import io

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    YOLO_CONF_DEFAULT, YOLO_CONF_MIN, YOLO_CONF_MAX,
    MODELS_DIR
)

# Global cached model
_detector_model = None


def load_detector():
    """
    Load the YOLO detector model once and cache it.

    Returns:
        YOLO model object

    Raises:
        FileNotFoundError: If models/best_detector.pt is missing
    """
    global _detector_model

    if _detector_model is not None:
        return _detector_model

    model_path = MODELS_DIR / "best_detector.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Detector model not found at {model_path}. "
            "Please ensure best_detector.pt exists in the models/ directory."
        )

    try:
        from ultralytics import YOLO
        _detector_model = YOLO(str(model_path))
        return _detector_model
    except Exception as e:
        raise RuntimeError(f"Failed to load YOLO model from {model_path}: {e}")


def _prepare_image(source: Union[str, Path, bytes, Image.Image]) -> Image.Image:
    """
    Prepare image for detection: load from various sources, convert to RGB,
    handle RGBA, grayscale, tiny and huge images.

    Args:
        source: file path (str/Path), bytes, or PIL Image

    Returns:
        PIL Image in RGB mode
    """
    # Load image based on source type
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    elif isinstance(source, bytes):
        img = Image.open(io.BytesIO(source))
    elif isinstance(source, Image.Image):
        img = source
    else:
        raise TypeError(f"Unsupported source type: {type(source)}. Expected path, bytes, or PIL Image.")

    # Convert to RGB
    if img.mode == 'RGBA':
        # Composite onto white background
        background = Image.new('RGB', img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[3])  # Use alpha channel as mask
        img = background
    elif img.mode == 'L':  # Grayscale
        img = img.convert('RGB')
    elif img.mode == 'P':  # Palette
        img = img.convert('RGB')
    elif img.mode != 'RGB':
        img = img.convert('RGB')

    return img


def _resize_if_needed(img: Image.Image, max_dim: int = 4000) -> Image.Image:
    """
    Resize huge images to max_dim while maintaining aspect ratio.
    Tiny images are kept as-is (YOLO handles them).

    Args:
        img: PIL Image
        max_dim: maximum dimension (width or height)

    Returns:
        Resized PIL Image if needed, otherwise original
    """
    width, height = img.size

    if max(width, height) > max_dim:
        if width > height:
            new_width = max_dim
            new_height = int(height * max_dim / width)
        else:
            new_height = max_dim
            new_width = int(width * max_dim / height)
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

    return img


def detect_image(
    source: Union[str, Path, bytes, Image.Image],
    conf: Optional[float] = None,
    imgsz: int = 640,
    iou: float = 0.7
) -> Dict[str, Any]:
    """
    Run detection on an image.

    Args:
        source: image file path (str/Path), bytes, or PIL Image
        conf: confidence threshold (default from config YOLO_CONF_DEFAULT)
        imgsz: inference image size (default 640)
        iou: NMS IoU threshold (default 0.7, YOLO default)

    Returns:
        Dict with:
            - 'annotated_image': PIL Image (RGB) with boxes, class names, confidences
            - 'detections': list of dicts with 'class', 'confidence', 'box' (pixels [x1,y1,x2,y2])
            - 'counts': dict with per-class counts {'Bird': n, 'drone': n}
    """
    # Validate confidence
    if conf is None:
        conf = YOLO_CONF_DEFAULT
    else:
        conf = max(YOLO_CONF_MIN, min(YOLO_CONF_MAX, conf))

    # Load model
    model = load_detector()

    # Prepare image
    img = _prepare_image(source)
    original_size = img.size  # (width, height)

    # Resize if huge (but keep original for annotation)
    img_for_inference = _resize_if_needed(img, max_dim=4000)

    # Run inference
    results = model.predict(
        source=img_for_inference,
        conf=conf,
        imgsz=imgsz,
        iou=iou,
        verbose=False
    )

    r = results[0]

    # Get class names from model (not hardcoded)
    class_names = model.names  # {0: 'Bird', 1: 'drone'}

    # Build detections list and annotated image
    detections = []
    counts = {'Bird': 0, 'drone': 0}

    # Create annotated image (copy of original)
    annotated = img.copy()
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(annotated)

    # Try to load a font, fall back to default
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        except:
            font = ImageFont.load_default()

    if r.boxes is not None and len(r.boxes) > 0:
        # Get boxes in xyxy format (pixels)
        boxes = r.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2] in pixels
        classes = r.boxes.cls.cpu().numpy().astype(int)
        confidences = r.boxes.conf.cpu().numpy()

        # Scale boxes if we resized for inference
        scale_x = original_size[0] / img_for_inference.size[0]
        scale_y = original_size[1] / img_for_inference.size[1]

        for box, cls_idx, conf_val in zip(boxes, classes, confidences):
            # Scale box to original image coordinates (keep as float for precision)
            x1, y1, x2, y2 = box
            x1 = x1 * scale_x
            y1 = y1 * scale_y
            x2 = x2 * scale_x
            y2 = y2 * scale_y

            # Clamp to image bounds
            x1 = max(0.0, min(x1, original_size[0] - 1))
            y1 = max(0.0, min(y1, original_size[1] - 1))
            x2 = max(0.0, min(x2, original_size[0] - 1))
            y2 = max(0.0, min(y2, original_size[1] - 1))

            class_name = class_names.get(cls_idx, f'class_{cls_idx}')

            # Store box as float for precision, convert to int only for drawing
            box_float = [x1, y1, x2, y2]
            box_int = [int(x1), int(y1), int(x2), int(y2)]

            detections.append({
                'class': class_name,
                'confidence': float(conf_val),
                'box': box_float  # pixels [x1, y1, x2, y2] as float
            })

            counts[class_name] = counts.get(class_name, 0) + 1

            # Draw box using integer coordinates
            color = (0, 255, 0) if class_name == 'Bird' else (255, 0, 0)
            draw.rectangle([int(x1), int(y1), int(x2), int(y2)], outline=color, width=3)

            # Draw label
            label = f"{class_name} {conf_val:.2f}"
            # Get text size
            try:
                bbox = draw.textbbox((x1, y1), label, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
            except:
                text_width, text_height = draw.textsize(label, font=font)

            # Draw label background
            draw.rectangle(
                [x1, y1 - text_height - 4, x1 + text_width + 4, y1],
                fill=color
            )
            # Draw label text
            draw.text((x1 + 2, y1 - text_height - 2), label, fill=(255, 255, 255), font=font)

    return {
        'annotated_image': annotated,
        'detections': detections,
        'counts': counts
    }


def self_test():
    """Quick self-test of the detection module."""
    print("Testing detect.py module...")

    # Test load_detector
    try:
        model = load_detector()
        print(f"✓ Model loaded: {model.names}")
    except Exception as e:
        print(f"✗ load_detector failed: {e}")
        return False

    # Test with a sample image if available
    sample_dir = Path(__file__).parent.parent / "app" / "sample_images"
    test_images = list(sample_dir.glob("*.jpg"))[:2]

    if test_images:
        for img_path in test_images:
            try:
                result = detect_image(img_path)
                print(f"✓ {img_path.name}: {result['counts']} detections={len(result['detections'])}")
                for det in result['detections'][:3]:
                    print(f"    {det['class']} conf={det['confidence']:.3f} box={det['box']}")
            except Exception as e:
                print(f"✗ detect_image failed on {img_path.name}: {e}")
                return False
    else:
        print("  No sample images found for testing")

    print("All tests passed!")
    return True


if __name__ == "__main__":
    success = self_test()
    sys.exit(0 if success else 1)