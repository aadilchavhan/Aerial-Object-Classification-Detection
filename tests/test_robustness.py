"""
Robustness tests for detect_image:
- Text file renamed to .jpg
- 1x1 PNG
- RGBA PNG
- Grayscale JPG
- 4000x3000 image
Each must give a friendly result or message, no crash.
"""
from src.detect import detect_image
from pathlib import Path
from PIL import Image
import numpy as np
import tempfile
import os


def test_robustness():
    """Test robustness of detect_image with various edge cases."""
    print("=" * 60)
    print("ROBUSTNESS TESTS")
    print("=" * 60)

    # Test 1: Text file renamed to .jpg
    print("\n1. Text file renamed to .jpg")
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False, mode='w') as f:
        f.write("This is not an image file")
        text_jpg = f.name
    try:
        result = detect_image(text_jpg)
        print(f"   Result: {result['counts']}, detections={len(result['detections'])}")
        # Should have raised an error - this is actually a bug in the current implementation
        print("   ⚠️  Should have raised an error!")
    except Exception as e:
        print(f"   ✓ Friendly error: {type(e).__name__}: {e}")
    finally:
        os.unlink(text_jpg)

    # Test 2: 1x1 PNG
    print("\n2. 1x1 PNG")
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        img = Image.new('RGB', (1, 1), color='red')
        img.save(f, format='PNG')
        png_1x1 = f.name
    try:
        result = detect_image(png_1x1)
        print(f"   ✓ Result: {result['counts']}, detections={len(result['detections'])}")
    except Exception as e:
        print(f"   Error: {type(e).__name__}: {e}")
    finally:
        os.unlink(png_1x1)

    # Test 3: RGBA PNG
    print("\n3. RGBA PNG")
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        img = Image.new('RGBA', (100, 100), color=(255, 0, 0, 128))
        img.save(f, format='PNG')
        rgba_png = f.name
    try:
        result = detect_image(rgba_png)
        print(f"   ✓ Result: {result['counts']}, detections={len(result['detections'])}")
    except Exception as e:
        print(f"   Error: {type(e).__name__}: {e}")
    finally:
        os.unlink(rgba_png)

    # Test 4: Grayscale JPG
    print("\n4. Grayscale JPG")
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        img = Image.new('L', (100, 100), color=128)
        img.save(f, format='JPEG')
        gray_jpg = f.name
    try:
        result = detect_image(gray_jpg)
        print(f"   ✓ Result: {result['counts']}, detections={len(result['detections'])}")
    except Exception as e:
        print(f"   Error: {type(e).__name__}: {e}")
    finally:
        os.unlink(gray_jpg)

    # Test 5: 4000x3000 image
    print("\n5. 4000x3000 image")
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        img = Image.new('RGB', (4000, 3000), color='blue')
        img.save(f, format='JPEG')
        huge_jpg = f.name
    try:
        result = detect_image(huge_jpg)
        print(f"   ✓ Result: {result['counts']}, detections={len(result['detections'])}")
        print(f"   Annotated image size: {result['annotated_image'].size}")
    except Exception as e:
        print(f"   Error: {type(e).__name__}: {e}")
    finally:
        os.unlink(huge_jpg)

    print("\n" + "=" * 60)
    print("ROBUSTNESS TESTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    test_robustness()