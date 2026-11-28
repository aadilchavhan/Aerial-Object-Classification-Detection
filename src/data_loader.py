"""
Data loader module for building tf.data datasets from classification_dataset.
Images remain as RAW float32 pixels in 0-255 range (no normalization here).
Each model will contain its own preprocessing layer.
"""
import tensorflow as tf
from src.config import (
    CLASSIFICATION_DATA_DIR, IMG_SIZE, BATCH_SIZE, SEED, CLASS_NAMES
)

AUTOTUNE = tf.data.AUTOTUNE


def get_datasets():
    """
    Build train, validation, and test tf.data.Dataset objects.

    Returns:
        train_ds, valid_ds, test_ds: tf.data.Dataset objects
    """
    # Training dataset (with shuffle)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        CLASSIFICATION_DATA_DIR / "train",
        class_names=CLASS_NAMES,
        label_mode="binary",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        shuffle=True,
    )

    # Validation dataset (no shuffle)
    valid_ds = tf.keras.utils.image_dataset_from_directory(
        CLASSIFICATION_DATA_DIR / "valid",
        class_names=CLASS_NAMES,
        label_mode="binary",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        shuffle=False,
    )

    # Test dataset (no shuffle)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        CLASSIFICATION_DATA_DIR / "test",
        class_names=CLASS_NAMES,
        label_mode="binary",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        seed=SEED,
        shuffle=False,
    )

    # Keep images as raw float32 in 0-255 range (no normalization)
    # Each model will handle its own preprocessing
    def to_float32(images, labels):
        return tf.cast(images, tf.float32), labels

    train_ds = train_ds.map(to_float32, num_parallel_calls=AUTOTUNE)
    valid_ds = valid_ds.map(to_float32, num_parallel_calls=AUTOTUNE)
    test_ds = test_ds.map(to_float32, num_parallel_calls=AUTOTUNE)

    # Cache and prefetch for performance
    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    valid_ds = valid_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    return train_ds, valid_ds, test_ds


def get_dataset_sizes():
    """
    Get the number of images in each split by counting files.

    Returns:
        dict: {'train': count, 'valid': count, 'test': count}
    """
    import os
    from pathlib import Path

    sizes = {}
    for split in ['train', 'valid', 'test']:
        count = 0
        split_dir = CLASSIFICATION_DATA_DIR / split
        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name
            if class_dir.exists():
                count += len(list(class_dir.glob('*')))
        sizes[split] = count
    return sizes


if __name__ == '__main__':
    # Quick test
    train_ds, valid_ds, test_ds = get_datasets()
    sizes = get_dataset_sizes()

    print("Dataset sizes:", sizes)

    # Check one batch from each
    for name, ds in [('train', train_ds), ('valid', valid_ds), ('test', test_ds)]:
        for images, labels in ds.take(1):
            print(f"\n{name}:")
            print(f"  images dtype: {images.dtype}, shape: {images.shape}")
            print(f"  labels dtype: {labels.dtype}, shape: {labels.shape}")
            print(f"  pixel range: [{tf.reduce_min(images):.1f}, {tf.reduce_max(images):.1f}]")
            print(f"  labels sample: {labels.numpy()[:5]}")