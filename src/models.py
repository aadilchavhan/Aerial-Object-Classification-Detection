"""
Model definitions for Aerial Object Classification.
Custom CNN with preprocessing layer built-in (Rescaling 1/255).
All layers are serializable built-in Keras layers (no Lambda).
"""
import tensorflow as tf
import keras
from src.config import IMG_SIZE, NUM_CLASSES
import hashlib
import os


def build_custom_cnn(input_shape=(224, 224, 3), num_classes=1):
    """
    Build a custom CNN for bird vs drone classification.

    Architecture:
    - Input(224, 224, 3)
    - Rescaling(1/255) INSIDE the model (serializable)
    - 4 blocks of [Conv2D(3x3, relu, padding='same') -> BatchNormalization -> MaxPooling]
      with 32, 64, 128, 256 filters
    - Dropout(0.25) after each block
    - GlobalAveragePooling2D
    - Dense(128, relu) -> Dropout(0.5)
    - Dense(1, sigmoid) for binary classification

    Args:
        input_shape: Tuple (height, width, channels)
        num_classes: Number of output classes (1 for binary with sigmoid)

    Returns:
        tf.keras.Model: Compiled model
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Preprocessing INSIDE the model: raw 0-255 -> 0-1
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="rescaling")(inputs)

    # Block 1: 32 filters
    x = tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1')(x)
    x = tf.keras.layers.BatchNormalization(name='bn1')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name='pool1')(x)
    x = tf.keras.layers.Dropout(0.25, name='drop1')(x)

    # Block 2: 64 filters
    x = tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2')(x)
    x = tf.keras.layers.BatchNormalization(name='bn2')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name='pool2')(x)
    x = tf.keras.layers.Dropout(0.25, name='drop2')(x)

    # Block 3: 128 filters
    x = tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv3')(x)
    x = tf.keras.layers.BatchNormalization(name='bn3')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name='pool3')(x)
    x = tf.keras.layers.Dropout(0.25, name='drop3')(x)

    # Block 4: 256 filters
    x = tf.keras.layers.Conv2D(256, (3, 3), activation='relu', padding='same', name='conv4')(x)
    x = tf.keras.layers.BatchNormalization(name='bn4')(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name='pool4')(x)
    x = tf.keras.layers.Dropout(0.25, name='drop4')(x)

    # Global pooling and dense layers
    x = tf.keras.layers.GlobalAveragePooling2D(name='gap')(x)
    x = tf.keras.layers.Dense(128, activation='relu', name='dense1')(x)
    x = tf.keras.layers.Dropout(0.5, name='drop_dense')(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='sigmoid', name='output')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="custom_cnn")
    return model


def build_mobilenetv2(input_shape=(224, 224, 3), num_classes=1):
    """
    Build a MobileNetV2 transfer learning model for bird vs drone classification.

    Architecture:
    - Input(224, 224, 3)
    - Rescaling(scale=1/127.5, offset=-1) INSIDE the model (equivalent to mobilenet_v2.preprocess_input)
    - MobileNetV2(include_top=False, weights="imagenet", input_shape=(224,224,3)) as base
    - GlobalAveragePooling2D
    - Dropout(0.3)
    - Dense(1, sigmoid) for binary classification

    Args:
        input_shape: Tuple (height, width, channels)
        num_classes: Number of output classes (1 for binary with sigmoid)

    Returns:
        tuple: (full_model, base_model)
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Preprocessing INSIDE the model: raw 0-255 -> [-1, 1] (matches mobilenet_v2.preprocess_input)
    # mobilenet_v2.preprocess_input: x = x / 127.5 - 1.0
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_preprocess")(inputs)

    # Base model (pretrained on ImageNet)
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        name="mobilenetv2_base"
    )

    # Freeze base initially
    base.trainable = False

    x = base(x, training=False)  # Ensure BN runs in inference mode
    x = tf.keras.layers.GlobalAveragePooling2D(name='gap')(x)
    x = tf.keras.layers.Dropout(0.3, name='drop_head')(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='sigmoid', name='output')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2")
    return model, base


def build_efficientnetb0(input_shape=(224, 224, 3), num_classes=1, weights_path=None):
    """
    Build an EfficientNetB0 transfer learning model for bird vs drone classification.

    Architecture:
    - Input(224, 224, 3) - RAW 0-255 pixels
    - EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224,224,3)) as base
      NOTE: Keras EfficientNetB0 already contains its own Rescaling/Normalization layers
      and expects RAW 0-255 pixels. Do NOT add any extra Rescaling or preprocess_input.
    - GlobalAveragePooling2D
    - Dropout(0.3)
    - Dense(1, sigmoid) for binary classification

    Args:
        input_shape: Tuple (height, width, channels)
        num_classes: Number of output classes (1 for binary with sigmoid)
        weights_path: Optional path to .h5 weights file. If given, loads weights from that file.
                      If None, uses weights="imagenet" (downloads). Raises on any error.

    Returns:
        tuple: (full_model, base_model)
    """
    inputs = tf.keras.Input(shape=input_shape, name="input_image")

    # Base model (pretrained on ImageNet) - expects raw 0-255 input
    # EfficientNetB0 has built-in preprocessing (Rescaling) inside the model
    if weights_path:
        # Load from explicit file path
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"EfficientNetB0 weights file not found: {weights_path}")
        base = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=None,
            input_shape=input_shape,
            name="efficientnetb0_base"
        )
        base.load_weights(weights_path)
    else:
        # Download from ImageNet - RAISE on any error (including 403)
        base = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            name="efficientnetb0_base"
        )

    # Freeze base initially
    base.trainable = False

    x = base(inputs, training=False)  # Ensure BN runs in inference mode
    x = tf.keras.layers.GlobalAveragePooling2D(name='gap')(x)
    x = tf.keras.layers.Dropout(0.3, name='drop_head')(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='sigmoid', name='output')(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="efficientnetb0")
    return model, base


def unfreeze_top_layers(model, base, n=30):
    """
    Unfreeze the last n layers of the base model, but keep ALL BatchNormalization layers frozen.

    Args:
        model: The full model (returned by build_mobilenetv2 or build_efficientnetb0)
        base: The base model (MobileNetV2 or EfficientNetB0)
        n: Number of layers from the end to unfreeze (default 30)

    Returns:
        int: Number of layers actually unfrozen
    """
    # First, make base trainable
    base.trainable = True

    # Freeze all layers, then unfreeze last n
    for layer in base.layers:
        layer.trainable = False

    # Unfreeze last n layers (but NOT BatchNormalization layers)
    unfrozen_count = 0
    for layer in base.layers[-n:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
            unfrozen_count += 1

    return unfrozen_count


if __name__ == '__main__':
    # Quick test
    model = build_custom_cnn()
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")

    print("\n\n=== MobileNetV2 ===")
    model2, base2 = build_mobilenetv2()
    model2.summary()
    print(f"\nTotal params: {model2.count_params():,}")
    print(f"Base trainable params (phase 1): {sum(p.numpy().size for p in base2.trainable_variables)}")
    unfrozen = unfreeze_top_layers(model2, base2, n=30)
    print(f"Unfrozen layers in phase 2: {unfrozen}")
    print(f"Trainable params in phase 2: {sum(p.numpy().size for p in model2.trainable_variables):,}")