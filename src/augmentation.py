"""
Data augmentation module for training set only.
Valid and test sets must NOT be augmented.
"""
import tensorflow as tf
from src.config import IMG_SIZE, SEED


def get_train_augmentation():
    """
    Returns a Keras Sequential model with augmentation layers applied to TRAIN set only.

    Augmentations:
    - Random horizontal flip
    - Random vertical flip
    - Random rotation (up to ~20 degrees = 0.35 radians)
    - Random zoom (up to 20% zoom-in + 20% zoom-out)
    - Random translation (up to 10% in each direction) - acts as random cropping
    - Random brightness
    Fill mode: "reflect"

    Returns:
        tf.keras.Sequential: Augmentation model
    """
    # Convert ~20 degrees to radians: 20 * pi / 180 ≈ 0.349
    rotation_factor = 0.35 / (2 * 3.14159)  # Keras expects factor in [0, 1] relative to 2π

    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        tf.keras.layers.RandomRotation(
            factor=rotation_factor,
            fill_mode="reflect",
            interpolation="bilinear",
            seed=SEED
        ),
        tf.keras.layers.RandomZoom(
            height_factor=(-0.2, 0.2),  # zoom in up to 20%, out up to 20%
            width_factor=(-0.2, 0.2),
            fill_mode="reflect",
            interpolation="bilinear",
            seed=SEED
        ),
        tf.keras.layers.RandomTranslation(
            height_factor=0.1,  # up to 10% translation (acts as random crop)
            width_factor=0.1,
            fill_mode="reflect",
            interpolation="bilinear",
            seed=SEED
        ),
        tf.keras.layers.RandomBrightness(
            factor=0.2,  # +/- 20% brightness
            seed=SEED
        ),
    ], name="train_augmentation")

    return aug


def apply_augmentation(dataset, augmentation_layer, training=True):
    """
    Apply augmentation to a dataset.

    Args:
        dataset: tf.data.Dataset
        augmentation_layer: Keras layer (e.g., from get_train_augmentation())
        training: bool, whether to apply augmentation (True for train, False for valid/test)

    Returns:
        tf.data.Dataset: Augmented dataset if training=True, else original
    """
    if not training:
        return dataset

    def augment(images, labels):
        # Augmentation layers expect batch input
        augmented = augmentation_layer(images, training=True)
        return augmented, labels

    return dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)


def get_class_weights():
    """
    Compute class weights from TRAIN folder counts.
    Formula: total / (2 * class_count)
    Expected: bird ≈ 0.94, drone ≈ 1.07

    Returns:
        dict: {0: weight_bird, 1: weight_drone}
    """
    from src.config import CLASSIFICATION_DATA_DIR, CLASS_NAMES
    import os

    counts = {}
    for class_name in CLASS_NAMES:
        class_dir = CLASSIFICATION_DATA_DIR / "train" / class_name
        counts[class_name] = len(list(class_dir.glob('*')))

    total = sum(counts.values())
    weights = {i: total / (2 * counts[cls]) for i, cls in enumerate(CLASS_NAMES)}
    return weights


if __name__ == '__main__':
    # Quick test
    aug = get_train_augmentation()
    print("Augmentation model:", aug)

    weights = get_class_weights()
    print("Class weights:", weights)