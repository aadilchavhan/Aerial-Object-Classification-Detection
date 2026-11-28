"""
STEP 8a: Prediction module for the deployed best_classifier.keras model.
Loads the model once (cached), provides predict_image() for single images.
Uses EXACTLY the same decode/resize ops as training pipeline.
"""
import json
import os
from pathlib import Path
from functools import lru_cache

import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image

# Import uncertainty band constants
from config import UNCERTAIN_LOW, UNCERTAIN_HIGH


def get_prediction_state(prob: float) -> str:
    """
    Determine the display state for a drone probability.

    Args:
        prob: Drone class probability (0.0 to 1.0)

    Returns:
        One of: "bird", "drone", "uncertain"
        - "bird" if prob < UNCERTAIN_LOW (below 0.20)
        - "drone" if prob > UNCERTAIN_HIGH (above 0.80)
        - "uncertain" if UNCERTAIN_LOW <= prob <= UNCERTAIN_HIGH (between 0.20 and 0.80)

    The band is FIXED and not tuned on any data.
    """
    if prob < UNCERTAIN_LOW:
        return "bird"
    elif prob > UNCERTAIN_HIGH:
        return "drone"
    else:
        return "uncertain"


@lru_cache(maxsize=1)
def load_best_model():
    """
    Load the deployment model from models/best_classifier.keras.
    Uses compile=False to avoid needing optimizer state.
    Cached so subsequent calls return the same model instance.
    """
    model_path = Path(__file__).parent.parent / "models" / "best_classifier.keras"
    model = load_model(str(model_path), compile=False)
    return model


def load_model_info():
    """
    Load class names, image size, and threshold from best_model_info.json.
    """
    info_path = Path(__file__).parent.parent / "models" / "best_model_info.json"
    with open(info_path, "r") as f:
        info = json.load(f)
    return info


def preprocess_image(image_input):
    """
    Preprocess a single image EXACTLY like the training pipeline:
    - Decode with tf.io.decode_image (channels=3, expand_animations=False)
    - Resize with tf.image.resize to 224x224 using bilinear interpolation
    - Convert to float32, keep raw 0-255 values (NO normalization - model has Rescaling)

    Args:
        image_input: file path (str/Path), bytes, or PIL Image

    Returns:
        tf.Tensor of shape (1, 224, 224, 3), dtype float32, values in [0, 255]
    """
    info = load_model_info()
    img_size = tuple(info.get("img_size", [224, 224]))

    # Handle different input types
    if isinstance(image_input, (str, Path)):
        # File path - read as bytes
        with open(image_input, "rb") as f:
            img_bytes = f.read()
    elif isinstance(image_input, bytes):
        img_bytes = image_input
    elif isinstance(image_input, Image.Image):
        # PIL Image - convert to bytes
        import io
        buf = io.BytesIO()
        image_input.save(buf, format="PNG")
        img_bytes = buf.getvalue()
    else:
        raise TypeError(f"Unsupported input type: {type(image_input)}")

    # Decode using TensorFlow ops (same as training pipeline)
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    # Resize with bilinear interpolation (same as training)
    img = tf.image.resize(img, img_size, method="bilinear")
    # Cast to float32, keep 0-255 range (model has its own Rescaling layer)
    img = tf.cast(img, tf.float32)
    # Add batch dimension
    img = tf.expand_dims(img, axis=0)
    return img


def predict_image(source):
    """
    Predict on a single image.

    Args:
        source: file path (str/Path), bytes, or PIL Image

    Returns:
        dict with keys:
            - label: "drone" if probability >= 0.5 else "bird"
            - drone_probability: float probability of drone class
            - confidence: probability of the predicted class
            - threshold: 0.5
            - state: "bird" | "drone" | "uncertain" (based on uncertainty band)
            - state_detail: human-readable description of the state
    """
    info = load_model_info()
    class_names = info.get("class_names", ["bird", "drone"])
    threshold = info.get("threshold", 0.5)

    model = load_best_model()

    # Preprocess
    img_tensor = preprocess_image(source)

    # Predict - model outputs probability of drone class (sigmoid)
    prob = float(model.predict(img_tensor, verbose=0)[0][0])

    # Determine state using uncertainty band
    state = get_prediction_state(prob)

    # Determine label and confidence based on state
    if state == "bird":
        label = class_names[0]  # "bird"
        confidence = 1.0 - prob
        state_detail = "Bird (high confidence)"
    elif state == "drone":
        label = class_names[1]  # "drone"
        confidence = prob
        state_detail = "Drone (high confidence)"
    else:  # uncertain
        # Still use 0.5 threshold for the actual label, but mark as uncertain
        if prob >= threshold:
            label = class_names[1]  # "drone"
            confidence = prob
            state_detail = f"Uncertain (low confidence) — leans drone (p={prob:.4f})"
        else:
            label = class_names[0]  # "bird"
            confidence = 1.0 - prob
            state_detail = f"Uncertain (low confidence) — leans bird (p={prob:.4f})"

    return {
        "label": label,
        "drone_probability": prob,
        "confidence": confidence,
        "threshold": threshold,
        "state": state,
        "state_detail": state_detail
    }


def main():
    """Command line entry: python -m src.predict <image_path>"""
    import sys
    if len(sys.argv) != 2:
        print("Usage: python -m src.predict <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    result = predict_image(image_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()