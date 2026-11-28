"""
STEP 8b: Streamlit Classification App for Bird vs Drone classification.
Features:
- Mode selector (Classification active, Detection disabled with hint)
- Model info from best_model_info.json
- File uploader with prediction display
- Grad-CAM checkbox with side-by-side overlay
- Sample images in app/sample_images/
- Robustness: exceptions -> st.error, no hard crash
"""

import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import json
import numpy as np
from PIL import Image
import io

# Import prediction and gradcam modules
from predict import load_best_model, predict_image, load_model_info, preprocess_image
from gradcam import gradcam_heatmap, overlay_heatmap, get_gradcam_overlay


@st.cache_resource
def load_model_cached():
    """Load the model once and cache it."""
    return load_best_model()


@st.cache_data
def load_info_cached():
    """Load model info once and cache it."""
    return load_model_info()


def main():
    st.set_page_config(
        page_title="Bird vs Drone Classifier",
        page_icon="🐦",
        layout="wide"
    )

    # Load model and info
    try:
        model = load_model_cached()
        info = load_info_cached()
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()

    # Title
    st.title("🐦 Bird vs Drone Classifier")
    st.caption("MobileNetV2 model trained on aerial imagery")

    # Scope note
    st.warning(
        "⚠️ **Scope note:** This model only knows two classes (bird and drone). "
        "Other flying objects such as aeroplanes, kites or helicopters will still be "
        "forced into one of the two classes."
    )

    # Sidebar: Mode selector
    st.sidebar.header("Mode")
    mode = st.sidebar.radio(
        "Select mode",
        ["Classification", "Detection"],
        index=0,
        help="Classification is active. Detection is a future feature."
    )

    if mode == "Detection":
        st.warning("⚠️ Detection mode is coming soon (Step 9). Please use Classification mode.")
        st.stop()

    # Sidebar: Model info
    st.sidebar.header("Model Info")
    st.sidebar.write(f"**Model:** {info.get('model_name', 'mobilenetv2').upper()}")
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

    # Main area: File uploader
    st.header("Upload Image")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "bmp", "tiff"],
        help="Upload a bird or drone image (max 10 MB)"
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
                    img = Image.open(path)
                    st.image(img, caption=name, use_container_width=True)
                    if st.button(f"Use {name}", key=f"btn_{name}"):
                        selected_sample = path
                except Exception as e:
                    st.error(f"Failed to load {name}: {e}")
            else:
                st.warning(f"{name} not found")

    # Determine input source
    image_source = None
    if uploaded_file is not None:
        image_source = uploaded_file.getvalue()
        display_image = Image.open(io.BytesIO(image_source))
    elif selected_sample is not None:
        image_source = selected_sample
        display_image = Image.open(selected_sample)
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
            if st.button("🔍 Predict", type="primary", use_container_width=True):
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
                    show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)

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
                            st.error(f"Grad-CAM generation failed: {e}")

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    # Footer
    st.divider()
    st.caption("Aerial Object Classification Project — Bird vs Drone | Step 8b: Streamlit App")


if __name__ == "__main__":
    main()