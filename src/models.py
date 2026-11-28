"""
Model definitions for Aerial Object Classification.
Custom CNN with preprocessing layer built-in (Rescaling 1/255).
All layers are serializable built-in Keras layers (no Lambda).
"""
import tensorflow as tf
from src.config import IMG_SIZE, NUM_CLASSES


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


if __name__ == '__main__':
    # Quick test
    model = build_custom_cnn()
    model.summary()
    print(f"\nTotal params: {model.count_params():,}")