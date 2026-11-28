"""
STEP 8a: Grad-CAM implementation for the MobileNetV2 model.
Builds gradient model by re-running layers, computes heatmap for drone class.
"""
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Rescaling
import numpy as np
import matplotlib.cm as cm
from PIL import Image
from pathlib import Path


def build_grad_model(model):
    """
    Build a gradient model that outputs:
    - The final 7x7x1280 feature map from MobileNetV2 base
    - The drone class probability (output of the model)

    The model structure is:
    Input -> Rescaling -> Functional (MobileNetV2 base) -> GlobalAveragePooling2D -> Dropout -> Dense(1, sigmoid)

    The base model's output is already the 7x7x1280 feature map (from out_relu).
    """
    # Get the base model (layer index 2: mobilenetv2_base)
    base_model = model.layers[2]  # Functional layer wrapping MobileNetV2

    # The base model output IS the 7x7x1280 feature map we need
    # Build the gradient model: input -> feature map (base output), drone_prob
    inp = Input(shape=(224, 224, 3), name="gradcam_input")

    # Re-run Rescaling layer (layer 1)
    x = model.layers[1](inp)  # Rescaling

    # Re-run base model - its output is the 7x7x1280 feature map
    feat = base_model(x)

    # Now run the remaining head layers on feat
    # Layer 3: GlobalAveragePooling2D
    x = model.layers[3](feat)  # gap
    # Layer 4: Dropout
    x = model.layers[4](x, training=False)  # drop_head
    # Layer 5: Dense(1, sigmoid)
    drone_prob = model.layers[5](x)  # output

    grad_model = Model(inputs=inp, outputs=[feat, drone_prob])
    print("Grad model built: feature map from base model output (7x7x1280)")
    return grad_model


def gradcam_heatmap(model, image_array):
    """
    Compute Grad-CAM heatmap for the drone class.

    Args:
        model: The loaded Keras model (best_classifier.keras)
        image_array: Preprocessed image tensor of shape (1, 224, 224, 3), float32, 0-255

    Returns:
        heatmap: numpy array of shape (224, 224), float32, normalized to [0, 1]
        drone_prob: float, the drone probability computed inside this function
    """
    grad_model = build_grad_model(model)

    with tf.GradientTape() as tape:
        # Watch the feature map
        feat, drone_prob = grad_model(image_array, training=False)
        tape.watch(feat)
        # drone_prob is already the output we want (probability of drone class)
        loss = drone_prob[0]  # scalar

    # Gradient of drone probability w.r.t. feature map
    grads = tape.gradient(loss, feat)

    # Global average pooling of gradients over spatial dimensions
    # grads shape: (1, 7, 7, 1280) -> pooled_grads: (1280,)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight feature channels by pooled gradients
    # feat shape: (1, 7, 7, 1280)
    feat = feat[0]  # (7, 7, 1280)
    heatmap = tf.reduce_sum(feat * pooled_grads, axis=-1)  # (7, 7)

    # ReLU
    heatmap = tf.maximum(heatmap, 0)

    # Normalize to 0-1
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val

    # Resize to 224x224
    heatmap = tf.image.resize(heatmap[..., tf.newaxis], (224, 224), method="bilinear")
    heatmap = heatmap[..., 0]  # (224, 224)

    return heatmap.numpy(), float(drone_prob[0])


def overlay_heatmap(image, heatmap, alpha=0.4):
    """
    Overlay a heatmap on an image using matplotlib's jet colormap.

    Args:
        image: numpy array of shape (H, W, 3) or (H, W, 4), uint8 or float [0, 255]
        heatmap: numpy array of shape (H, W), float [0, 1]
        alpha: transparency of the heatmap overlay

    Returns:
        overlay: RGB numpy array of shape (H, W, 3), uint8
    """
    # Ensure image is uint8 [0, 255]
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    # Apply jet colormap to heatmap
    # cm.jet returns RGBA in [0, 1], we want RGB
    colored_heatmap = cm.jet(heatmap)[:, :, :3]  # (H, W, 3), float [0, 1]
    colored_heatmap = (colored_heatmap * 255).astype(np.uint8)

    # Blend
    overlay = (1 - alpha) * image + alpha * colored_heatmap
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    return overlay


def get_gradcam_overlay(model, image_input, alpha=0.4):
    """
    Convenience function: takes raw image input (path/bytes/PIL),
    returns original image array and overlay with heatmap.
    """
    from predict import preprocess_image, load_model_info

    info = load_model_info()
    img_size = tuple(info.get("img_size", [224, 224]))

    # Preprocess for model
    img_tensor = preprocess_image(image_input)

    # Get heatmap and probability
    heatmap, drone_prob = gradcam_heatmap(model, img_tensor)

    # Get original image for overlay (resize to 224x224, keep 0-255)
    # We need to decode the original without the model's preprocessing
    if isinstance(image_input, (str, Path)):
        with open(image_input, "rb") as f:
            img_bytes = f.read()
    elif isinstance(image_input, bytes):
        img_bytes = image_input
    elif isinstance(image_input, Image.Image):
        import io
        buf = io.BytesIO()
        image_input.save(buf, format="PNG")
        img_bytes = buf.getvalue()
    else:
        raise TypeError(f"Unsupported input type: {type(image_input)}")

    # Decode and resize for display
    orig_img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    orig_img = tf.image.resize(orig_img, img_size, method="bilinear")
    orig_img = tf.cast(orig_img, tf.uint8).numpy()  # (224, 224, 3), uint8

    # Create overlay
    overlay = overlay_heatmap(orig_img, heatmap, alpha)

    return orig_img, overlay, heatmap, drone_prob


if __name__ == "__main__":
    # Quick test
    from predict import load_best_model
    model = load_best_model()
    print("Grad-CAM module loaded successfully")