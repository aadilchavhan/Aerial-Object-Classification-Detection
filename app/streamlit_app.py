"""
STEP 10b: Streamlit App for Aerial Object Classification & Detection.
Features:
- Classification mode: Bird vs Drone classification with Grad-CAM
- Detection mode: YOLOv8 object detection with boxes
- Both modes share model info sidebar
- Robustness: exceptions -> st.error, no hard crash
"""

import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import json
import numpy as np
from PIL import Image, UnidentifiedImageError
import io
import logging

# Configure logging for technical errors
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("streamlit_app")

# Import prediction and gradcam modules
from predict import load_best_model, predict_image, load_model_info, preprocess_image
from gradcam import gradcam_heatmap, overlay_heatmap, get_gradcam_overlay
from detect import load_detector, detect_image
from config import YOLO_CONF_DEFAULT, YOLO_CONF_MIN, YOLO_CONF_MAX


def load_image_safe(source, source_name="image"):
    """
    Safely load an image from various sources with unified error handling.
    Catches all decode/file errors, logs technical details to console,
    and raises a clean user-friendly ValueError.

    Args:
        source: file path (str/Path), bytes, or PIL Image
        source_name: descriptive name for error messages

    Returns:
        PIL Image in RGB mode

    Raises:
        ValueError: with user-friendly error message if loading fails
    """
    user_msg = "This file could not be read as an image. Please upload a JPG or PNG."
    try:
        if isinstance(source, (str, Path)):
            img = Image.open(source)
        elif isinstance(source, bytes):
            img = Image.open(io.BytesIO(source))
        elif isinstance(source, Image.Image):
            img = source
        else:
            logger.error(f"Unsupported source type: {type(source)}")
            raise TypeError(f"Unsupported source type: {type(source)}")

        # Force load to trigger decode errors (e.g., truncated files)
        img.load()

        # Convert to RGB
        if img.mode == 'RGBA':
            background = Image.new('RGB', img.size, (255, 255, 255))
            background.paste(img, mask=img.split()[3])
            img = background
        elif img.mode in ('L', 'P'):
            img = img.convert('RGB')
        elif img.mode != 'RGB':
            img = img.convert('RGB')

        return img

    except UnidentifiedImageError as e:
        logger.error(f"UnidentifiedImageError for {source_name}: {e}")
        raise ValueError(user_msg)
    except FileNotFoundError as e:
        logger.error(f"FileNotFoundError for {source_name}: {e}")
        raise ValueError(user_msg)
    except PermissionError as e:
        logger.error(f"PermissionError for {source_name}: {e}")
        raise ValueError(user_msg)
    except OSError as e:
        logger.error(f"OSError (truncated/corrupt file) for {source_name}: {e}")
        raise ValueError(user_msg)
    except ValueError as e:
        logger.error(f"ValueError for {source_name}: {e}")
        raise ValueError(user_msg)
    except Exception as e:
        logger.error(f"Unexpected exception loading {source_name}: {type(e).__name__}: {e}")
        raise ValueError(user_msg)


@st.cache_resource
def load_model_cached():
    """Load the classification model once and cache it."""
    return load_best_model()


@st.cache_resource
def load_detector_cached():
    """Load the detection model once and cache it."""
    return load_detector()


@st.cache_data
def load_info_cached():
    """Load model info once and cache it."""
    return load_model_info()


def run_classification_mode(model, info):
    """Run the Classification mode UI."""
    # File uploader
    st.header("Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Upload a bird or drone image (max 10 MB)",
        key="classification_uploader"
    )

    # Sample images section
    st.header("Or Try Sample Images")
    sample_dir = Path(__file__).parent / "sample_images"
    sample_files = {
        "Bird 1": sample_dir / "bird_1.jpg",
        "Bird 2": sample_dir / "bird_2.jpg",
        "Drone 1": sample_dir / "drone_1.jpg",
        "Drone 2": sample_dir / "drone_2.jpg"
    }

    cols = st.columns(4)
    selected_sample = None
    for idx, (name, path) in enumerate(sample_files.items()):
        with cols[idx]:
            if path.exists():
                try:
                    img = load_image_safe(path, name)
                    st.image(img, caption=name, use_container_width=True)
                    if st.button(f"Use {name}", key=f"cls_btn_{name}"):
                        selected_sample = path
                except ValueError as e:
                    st.error(str(e))
            else:
                st.warning(f"{name} not found")

    # Determine input source
    image_source = None
    if uploaded_file is not None:
        image_source = uploaded_file.getvalue()
        try:
            display_image = load_image_safe(image_source, "uploaded image")
        except ValueError as e:
            st.error(str(e))
            display_image = None
    elif selected_sample is not None:
        image_source = selected_sample
        try:
            display_image = load_image_safe(selected_sample, selected_sample.name)
        except ValueError as e:
            st.error(str(e))
            display_image = None
    else:
        display_image = None

    # Process image if available
    if display_image is not None:
        st.header("Prediction")

        # Show original image
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(display_image, caption="Input Image", use_container_width=True)

        with col2:
            # Predict button
            if st.button("🔍 Predict", type="primary", use_container_width=True, key="cls_predict"):
                try:
                    with st.spinner("Running prediction..."):
                        result = predict_image(image_source)

                    # Display prediction
                    label = result["label"]
                    prob = result["drone_probability"]
                    confidence = result["confidence"]
                    threshold = result["threshold"]
                    state = result.get("state", "bird")
                    state_detail = result.get("state_detail", "")

                    # Color coding based on state
                    if state == "drone":
                        st.success(f"### 🎯 **DRONE** (probability: {prob:.4f})")
                    elif state == "bird":
                        st.info(f"### 🐦 **BIRD** (drone probability: {prob:.4f})")
                    else:  # uncertain
                        st.warning(f"### ❓ **UNCERTAIN** (drone probability: {prob:.4f})")
                        st.write(f"**{state_detail}**")

                    st.write(f"**Confidence:** {confidence:.4f}")
                    st.write(f"**Threshold:** {threshold}")
                    st.write(f"**Raw drone probability:** {prob:.6f}")
                    st.write(f"**State:** {state}")

                    # Progress bar for probability
                    st.progress(min(max(prob, 0.0), 1.0), text=f"Drone probability: {prob:.1%}")

                    # Grad-CAM checkbox
                    st.divider()
                    show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True, key="cls_gradcam")

                    if show_gradcam:
                        try:
                            with st.spinner("Generating Grad-CAM..."):
                                orig_img, overlay, heatmap, drone_prob = get_gradcam_overlay(model, image_source)

                            # Side-by-side display
                            st.subheader("Grad-CAM Visualization")
                            gc_col1, gc_col2 = st.columns(2)

                            with gc_col1:
                                st.image(orig_img, caption="Original", use_container_width=True)

                            with gc_col2:
                                st.image(overlay, caption=f"Grad-CAM Overlay (α=0.4)\nDrone prob: {drone_prob:.4f}", use_container_width=True)

                            # Heatmap stats
                            st.caption(f"Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}], mean: {heatmap.mean():.4f}")

                        except Exception as e:
                            logger.error(f"Grad-CAM generation failed: {e}")
                            st.error(f"Grad-CAM generation failed.")

                except Exception as e:
                    logger.error(f"Prediction failed: {e}")
                    st.error(f"Prediction failed.")


def run_detection_mode(info):
    """Run the Detection mode UI."""
    # Confidence slider
    st.sidebar.header("Detection Settings")
    conf = st.sidebar.slider(
        "Confidence Threshold",
        min_value=YOLO_CONF_MIN,
        max_value=YOLO_CONF_MAX,
        value=YOLO_CONF_DEFAULT,
        step=0.05,
        help="Lower value finds more objects but also more false alarms. Default from validation set optimization."
    )

    # Detection sample images
    st.header("Or Try Detection Sample Images")
    det_sample_dir = Path(__file__).parent / "sample_images"
    det_sample_files = {
        "Several Birds": det_sample_dir / "det_birds_multi.jpg",
        "Drone": det_sample_dir / "det_drone.jpg",
        "Small Bird in Sky": det_sample_dir / "det_bird_small.jpg",
        "Background": det_sample_dir / "det_background.jpg"
    }

    cols = st.columns(4)
    selected_det_sample = None
    for idx, (name, path) in enumerate(det_sample_files.items()):
        with cols[idx]:
            if path.exists():
                try:
                    img = load_image_safe(path, name)
                    st.image(img, caption=name, use_container_width=True)
                    if st.button(f"Use {name}", key=f"det_btn_{name}"):
                        selected_det_sample = path
                except ValueError as e:
                    st.error(str(e))
            else:
                st.warning(f"{name} not found")

    # File uploader
    st.header("Upload Image for Detection")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png"],
        help="Upload an image for bird/drone detection",
        key="detection_uploader"
    )

    # Determine input source
    image_source = None
    if uploaded_file is not None:
        image_source = uploaded_file.getvalue()
        try:
            display_image = load_image_safe(image_source, "uploaded image")
        except ValueError as e:
            st.error(str(e))
            display_image = None
    elif selected_det_sample is not None:
        image_source = selected_det_sample
        try:
            display_image = load_image_safe(selected_det_sample, selected_det_sample.name)
        except ValueError as e:
            st.error(str(e))
            display_image = None
    else:
        display_image = None

    # Process image if available
    if display_image is not None:
        st.header("Detection Results")

        try:
            with st.spinner("Running detection..."):
                result = detect_image(image_source, conf=conf)

            annotated_img = result['annotated_image']
            detections = result['detections']
            counts = result['counts']

            # Show annotated image
            st.subheader("Annotated Image")
            st.image(annotated_img, caption=f"Detections at confidence ≥ {conf:.2f}", use_container_width=True)

            # Per-class counts
            st.subheader("Per-Class Counts")
            count_cols = st.columns(len(counts) if counts else 2)
            for idx, (cls_name, count) in enumerate(counts.items()):
                with count_cols[idx % len(count_cols)]:
                    st.metric(cls_name, count)

            # Detections table
            if detections:
                st.subheader("Detections")
                import pandas as pd
                det_df = pd.DataFrame(detections)
                # Reorder columns and format
                det_df = det_df[['class', 'confidence', 'box']]
                # Round confidence to 2 decimals
                det_df['confidence'] = det_df['confidence'].apply(lambda x: f"{x:.2f}")
                # Round box coordinates to integers
                det_df['box'] = det_df['box'].apply(lambda b: f"[{int(round(b[0]))}, {int(round(b[1]))}, {int(round(b[2]))}, {int(round(b[3]))}]")
                st.dataframe(det_df, use_container_width=True, hide_index=True)
            else:
                st.info("No detections found at this confidence threshold.")

            # Download button for annotated image
            buf = io.BytesIO()
            annotated_img.save(buf, format='PNG')
            buf.seek(0)
            st.download_button(
                label="📥 Download Annotated Image",
                data=buf,
                file_name="detection_result.png",
                mime="image/png"
            )

        except Exception as e:
            logger.error(f"Detection failed: {e}")
            st.error(f"Detection failed.")


def main():
    st.set_page_config(
        page_title="Aerial Object Classification & Detection",
        page_icon="🐦",
        layout="wide"
    )

    # Load model info (shared)
    try:
        info = load_info_cached()
    except Exception as e:
        logger.error(f"Failed to load model info: {e}")
        st.error(f"Failed to load model info.")
        st.stop()

    # Title
    st.title("Aerial Object Classification & Detection")
    st.caption("This app classifies images as Bird or Drone and detects them with bounding boxes.")

    # Scope note (shared)
    st.warning(
        "⚠️ **Scope note:** The detector knows only Bird and drone, "
        "small or distant objects can be missed, "
        "and the 9 test images without labels in the dataset were found to contain drones."
    )

    # Sidebar: Mode selector
    st.sidebar.header("Mode")
    mode = st.sidebar.radio(
        "Select mode",
        ["Classification", "Detection"],
        index=0,
        help="Choose between image classification or object detection"
    )

    # Sidebar: Model info (shared)
    st.sidebar.header("Model Info")
    st.sidebar.write(f"**Classification Model:** {info.get('model_name', 'mobilenetv2').upper()}")
    st.sidebar.write(f"**Selection Rule:** {info.get('selection_rule', 'Highest drone recall on VALID set')}")

    valid_metrics = info.get('valid_metrics', {})
    test_metrics = info.get('test_metrics', {})

    st.sidebar.write("**Validation Metrics:**")
    st.sidebar.write(f"- Accuracy: {valid_metrics.get('accuracy', 0):.4f}")
    st.sidebar.write(f"- Drone Recall: {valid_metrics.get('drone_recall', 0):.4f}")
    st.sidebar.write(f"- Drone F1: {valid_metrics.get('drone_f1', 0):.4f}")
    st.sidebar.write(f"- AUC: {valid_metrics.get('auc', 0):.4f}")

    st.sidebar.write("**Test Metrics:**")
    st.sidebar.write(f"- Accuracy: {test_metrics.get('accuracy', 0):.4f}")
    st.sidebar.write(f"- Drone Recall: {test_metrics.get('drone_recall', 0):.4f}")
    st.sidebar.write(f"- Drone F1: {test_metrics.get('drone_f1', 0):.4f}")
    st.sidebar.write(f"- AUC: {test_metrics.get('auc', 0):.4f}")

    st.sidebar.write(f"**File Size:** {info.get('file_size_mb', 0):.2f} MB")
    st.sidebar.write(f"**Params:** {info.get('total_params', 0):,}")
    st.sidebar.write(f"**Inference Time:** {info.get('inference_time_ms', 0):.1f} ms/image")

    if mode == "Classification":
        # Load classification model
        try:
            model = load_model_cached()
        except Exception as e:
            logger.error(f"Failed to load classification model: {e}")
            st.error(f"Failed to load classification model.")
            st.stop()
        run_classification_mode(model, info)
    else:  # Detection
        # Load detection model
        try:
            load_detector_cached()  # Verify it loads
        except Exception as e:
            logger.error(f"Failed to load detection model: {e}")
            st.error(f"Failed to load detection model.")
            st.stop()
        run_detection_mode(info)

    # Footer
    st.divider()
    st.caption("Aerial Object Classification & Detection — Bird vs Drone")


if __name__ == "__main__":
    main()
