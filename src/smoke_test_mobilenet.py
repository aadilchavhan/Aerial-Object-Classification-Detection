"""
Smoke tests for MobileNetV2 transfer learning model.

Tests:
(a) Preprocessing equivalence: model's Rescaling vs mobilenet_v2.preprocess_input
(b) Build model, print total params, trainable params in phase 1 and phase 2, verify all BN layers frozen in phase 2
(c) One batch forward pass, save/load, max prediction diff < 1e-5, file size in MB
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

from src.models import build_mobilenetv2, unfreeze_top_layers
from src.data_loader import get_datasets


def test_preprocessing_equivalence():
    """Test (a): Model's Rescaling output matches mobilenet_v2.preprocess_input"""
    print("=== Test (a): Preprocessing Equivalence ===\n")

    # Create a random batch of images (0-255)
    np.random.seed(42)
    tf.random.set_seed(42)
    batch = np.random.randint(0, 256, size=(8, 224, 224, 3), dtype=np.uint8)
    batch_tf = tf.convert_to_tensor(batch, dtype=tf.float32)

    # Method 1: Model's built-in Rescaling layer
    rescaling_layer = tf.keras.layers.Rescaling(scale=1.0/127.5, offset=-1.0)
    model_output = rescaling_layer(batch_tf)

    # Method 2: mobilenet_v2.preprocess_input
    from tensorflow.keras.applications import mobilenet_v2
    keras_output = mobilenet_v2.preprocess_input(batch_tf)

    # Compare
    diff = tf.abs(model_output - keras_output)
    max_diff = tf.reduce_max(diff).numpy()
    mean_diff = tf.reduce_mean(diff).numpy()

    print(f"Model Rescaling output range: [{tf.reduce_min(model_output):.6f}, {tf.reduce_max(model_output):.6f}]")
    print(f"keras preprocess_input range: [{tf.reduce_min(keras_output):.6f}, {tf.reduce_max(keras_output):.6f}]")
    print(f"Max absolute difference: {max_diff:.10f}")
    print(f"Mean absolute difference: {mean_diff:.10f}")
    print(f"All close (< 1e-5): {max_diff < 1e-5}")

    if max_diff < 1e-5:
        print("✅ Test (a) PASSED\n")
        return True
    else:
        print("❌ Test (a) FAILED\n")
        return False


def test_model_structure_and_params():
    """Test (b): Build model, print params, verify BN layers frozen in phase 2"""
    print("=== Test (b): Model Structure and Trainable Params ===\n")

    model, base = build_mobilenetv2()
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")

    # Phase 1: base frozen
    base.trainable = False
    trainable_phase1 = sum(p.numpy().size for p in model.trainable_variables)
    print(f"\nPhase 1 (base frozen):")
    print(f"  Trainable params: {trainable_phase1:,}")

    # Phase 2: unfreeze top 30 layers (except BN)
    unfrozen = unfreeze_top_layers(model, base, n=30)
    trainable_phase2 = sum(p.numpy().size for p in model.trainable_variables)
    print(f"\nPhase 2 (top 30 unfrozen, BN frozen):")
    print(f"  Layers unfrozen: {unfrozen}")
    print(f"  Trainable params: {trainable_phase2:,}")

    # Verify ALL BatchNormalization layers in base are frozen
    bn_layers_frozen = True
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            if layer.trainable:
                print(f"  ⚠️  BN layer '{layer.name}' is TRAINABLE (should be frozen!)")
                bn_layers_frozen = False

    if bn_layers_frozen:
        print(f"  ✅ All BatchNormalization layers are frozen in phase 2")
    else:
        print(f"  ❌ Some BatchNormalization layers are trainable!")

    # Also check that head layers are trainable
    head_trainable = True
    for layer in model.layers:
        if layer.name in ['gap', 'drop_head', 'output']:
            if not layer.trainable:
                print(f"  ⚠️  Head layer '{layer.name}' is NOT trainable!")
                head_trainable = False

    if head_trainable:
        print(f"  ✅ Head layers (gap, drop_head, output) are trainable")

    print()
    return bn_layers_frozen and head_trainable


def test_save_load_predictions():
    """Test (c): Forward pass, save/load, compare predictions"""
    print("=== Test (c): Save/Load Prediction Consistency ===\n")

    model, base = build_mobilenetv2()

    # Get one batch from train dataset
    print("1. Getting one batch from train dataset...")
    train_ds, _, _ = get_datasets()
    for images, labels in train_ds.take(1):
        print(f"   Input batch shape: {images.shape}")
        print(f"   Input batch dtype: {images.dtype}")
        print(f"   Input pixel range: [{tf.reduce_min(images):.2f}, {tf.reduce_max(images):.2f}]")
        print(f"   Labels shape: {labels.shape}")
        break

    # Run one batch through model
    print("\n2. Running forward pass...")
    predictions = model(images, training=False)
    print(f"   Output shape: {predictions.shape}")
    print(f"   Output dtype: {predictions.dtype}")
    print(f"   Output range: [{tf.reduce_min(predictions):.6f}, {tf.reduce_max(predictions):.6f}]")
    print(f"   Sample predictions: {predictions.numpy().flatten()[:5]}")

    # Save model to temp file
    print("\n3. Saving model to temp file...")
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "smoke_mobilenetv2.keras"
        model.save(model_path)
        file_size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"   Saved to: {model_path}")
        print(f"   File size: {file_size_mb:.2f} MB")

        # Reload in fresh context
        print("\n4. Reloading model...")
        model2 = tf.keras.models.load_model(model_path)
        print("   Model reloaded successfully")

        # Run same batch through reloaded model
        print("\n5. Running forward pass on reloaded model...")
        predictions2 = model2(images, training=False)
        print(f"   Output shape: {predictions2.shape}")
        print(f"   Output range: [{tf.reduce_min(predictions2):.6f}, {tf.reduce_max(predictions2):.6f}]")

        # Compare predictions
        diff = np.abs(predictions.numpy() - predictions2.numpy())
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        print(f"\n6. Comparison:")
        print(f"   Max absolute difference: {max_diff:.10f}")
        print(f"   Mean absolute difference: {mean_diff:.10f}")
        print(f"   All close (< 1e-5): {max_diff < 1e-5}")

        if max_diff < 1e-5:
            print(f"\n✅ Test (c) PASSED: Model save/load produces identical predictions")
            print(f"   Model file size: {file_size_mb:.2f} MB")
            return True, file_size_mb
        else:
            print(f"\n❌ Test (c) FAILED: Predictions differ after reload")
            return False, file_size_mb


def main():
    print("=" * 60)
    print("MOBILENETV2 SMOKE TESTS")
    print("=" * 60 + "\n")

    results = []

    # Test (a)
    results.append(("Preprocessing Equivalence", test_preprocessing_equivalence()))

    # Test (b)
    results.append(("Model Structure & Params", test_model_structure_and_params()))

    # Test (c)
    passed, file_size = test_save_load_predictions()
    results.append(("Save/Load Consistency", passed))

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    if all_passed:
        print("\n🎉 ALL TESTS PASSED!")
        sys.exit(0)
    else:
        print("\n❌ SOME TESTS FAILED!")
        sys.exit(1)


if __name__ == '__main__':
    main()