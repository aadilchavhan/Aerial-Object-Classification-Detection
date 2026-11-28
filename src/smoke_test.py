"""
Smoke test for custom CNN model.
Builds model, runs one batch, saves and reloads, compares predictions.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import sys
import tempfile
import numpy as np
import tensorflow as tf
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models import build_custom_cnn
from src.data_loader import get_datasets


def main():
    print("=== Smoke Test for Custom CNN ===\n")

    # Build model
    print("1. Building model...")
    model = build_custom_cnn()
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")

    # Get one batch from train dataset
    print("\n2. Getting one batch from train dataset...")
    train_ds, _, _ = get_datasets()
    for images, labels in train_ds.take(1):
        print(f"   Input batch shape: {images.shape}")
        print(f"   Input batch dtype: {images.dtype}")
        print(f"   Input pixel range: [{tf.reduce_min(images):.2f}, {tf.reduce_max(images):.2f}]")
        print(f"   Labels shape: {labels.shape}")
        break

    # Run one batch through model
    print("\n3. Running forward pass...")
    predictions = model(images, training=False)
    print(f"   Output shape: {predictions.shape}")
    print(f"   Output dtype: {predictions.dtype}")
    print(f"   Output range: [{tf.reduce_min(predictions):.6f}, {tf.reduce_max(predictions):.6f}]")
    print(f"   Sample predictions: {predictions.numpy().flatten()[:5]}")

    # Save model to temp file
    print("\n4. Saving model to temp file...")
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "smoke_model.keras"
        model.save(model_path)
        print(f"   Saved to: {model_path}")

        # Reload in fresh context (new model instance)
        print("\n5. Reloading model...")
        model2 = tf.keras.models.load_model(model_path)
        print("   Model reloaded successfully")

        # Run same batch through reloaded model
        print("\n6. Running forward pass on reloaded model...")
        predictions2 = model2(images, training=False)
        print(f"   Output shape: {predictions2.shape}")
        print(f"   Output range: [{tf.reduce_min(predictions2):.6f}, {tf.reduce_max(predictions2):.6f}]")

        # Compare predictions
        diff = np.abs(predictions.numpy() - predictions2.numpy())
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        print(f"\n7. Comparison:")
        print(f"   Max absolute difference: {max_diff:.10f}")
        print(f"   Mean absolute difference: {mean_diff:.10f}")
        print(f"   All close (< 1e-5): {max_diff < 1e-5}")

        if max_diff < 1e-5:
            print("\n✅ SMOKE TEST PASSED: Model save/load produces identical predictions")
        else:
            print("\n❌ SMOKE TEST FAILED: Predictions differ after reload")
            sys.exit(1)


if __name__ == '__main__':
    from pathlib import Path
    main()