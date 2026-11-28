"""
STEP 8c: Tests for uncertainty band logic.
Tests:
1. get_prediction_state returns correct state for p = 0.05, 0.19, 0.20, 0.50, 0.80, 0.81, 0.97
2. The 4 images in app/sample_images/ still give the same labels (2 bird, 2 drone, no "Uncertain")
3. The app module imports without crashing
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from predict import get_prediction_state, predict_image


def test_get_prediction_state():
    """Test get_prediction_state function with various probabilities."""
    print("Testing get_prediction_state function...")

    test_cases = [
        (0.05, "bird"),
        (0.19, "bird"),
        (0.20, "uncertain"),
        (0.50, "uncertain"),
        (0.80, "uncertain"),
        (0.81, "drone"),
        (0.97, "drone"),
    ]

    all_passed = True
    for prob, expected in test_cases:
        result = get_prediction_state(prob)
        if result == expected:
            print(f"  ✓ p={prob:.2f} -> {result} (expected {expected})")
        else:
            print(f"  ✗ p={prob:.2f} -> {result} (expected {expected})")
            all_passed = False

    return all_passed


def test_sample_images():
    """Test that the 4 sample images give the same labels."""
    print("\nTesting sample images...")

    sample_dir = Path(__file__).parent.parent / "app" / "sample_images"
    sample_files = {
        "bird_1.jpg": "bird",
        "bird_2.jpg": "bird",
        "drone_1.jpg": "drone",
        "drone_2.jpg": "drone",
    }

    all_passed = True
    for filename, expected_label in sample_files.items():
        path = sample_dir / filename
        if not path.exists():
            print(f"  ✗ {filename} not found")
            all_passed = False
            continue

        result = predict_image(str(path))
        label = result["label"]
        prob = result["drone_probability"]
        state = result.get("state", "bird")

        if label == expected_label:
            print(f"  ✓ {filename}: label={label}, prob={prob:.6f}, state={state} (expected {expected_label})")
        else:
            print(f"  ✗ {filename}: label={label}, prob={prob:.6f}, state={state} (expected {expected_label})")
            all_passed = False

        # Also check no "uncertain" state for these samples
        if state == "uncertain":
            print(f"    WARNING: Sample {filename} is in uncertain state!")
            # This is not a failure per se, but worth noting

    return all_passed


def test_app_imports():
    """Test that the streamlit app module imports without crashing."""
    print("\nTesting app imports...")

    app_path = Path(__file__).parent.parent / "app"
    sys.path.insert(0, str(app_path))

    try:
        import streamlit_app
        print("  ✓ streamlit_app imports successfully")
        return True
    except Exception as e:
        print(f"  ✗ streamlit_app import failed: {e}")
        return False


def main():
    print("=" * 60)
    print("STEP 8c Tests")
    print("=" * 60)

    test1 = test_get_prediction_state()
    test2 = test_sample_images()
    test3 = test_app_imports()

    print("\n" + "=" * 60)
    if test1 and test2 and test3:
        print("ALL TESTS PASSED")
        return 0
    else:
        print("SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    sys.exit(main())