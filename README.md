# Aerial Object Classification & Detection (Bird vs Drone)

**Course Project** — Deadline: 4 December 2026

This project classifies aerial images as **bird** or **drone** using deep learning, with a companion object detection mode using YOLOv8n.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Model Selection & Results](#model-selection--results)
3. [Uncertainty Band](#uncertainty-band)
4. [Known Limitations](#known-limitations)
5. [Dataset](#dataset)
6. [Installation](#installation)
7. [Running the App](#running-the-app)
8. [Project Structure](#project-structure)
9. [Training & Evaluation Details](#training--evaluation-details)
10. [Statistical Significance](#statistical-significance)
11. [Reproducibility](#reproducibility)
12. [Tools Used](#tools-used)
13. [Development Log](#development-log)

---

## Project Overview

- **Task**: Binary classification of aerial images (bird vs drone) + object detection
- **Models trained**: Custom CNN, MobileNetV2 (transfer learning), EfficientNetB0 (transfer learning)
- **Selected model**: **MobileNetV2** — highest drone recall on validation set (0.9867)
- **Detection model**: YOLOv8n fine-tuned on bird/drone detection dataset
- **Framework**: TensorFlow/Keras 3.12.4, Ultralytics YOLOv8, Streamlit

---

## Results at a Glance

### Model Comparison (Classification)

| Model | Val Drone Recall | Test Accuracy | Test Drone Recall | Size (MB) |
|-------|------------------|---------------|-------------------|-----------|
| Custom CNN | 0.8311 | 0.8744 | 0.8404 | 4.93 |
| **MobileNetV2** | **0.9867** | **0.9860** | **0.9787** | 9.17 |
| EfficientNetB0 | 0.9689 | 0.9674 | 0.9362 | 27.59 |

### Inference Speed (CPU, batch=1)

| Model | Median ms/image | Range (ms) |
|-------|-----------------|------------|
| Custom CNN | 127.51 | 125.70 – 128.04 |
| MobileNetV2 | 241.87 | 238.18 – 244.32 |
| EfficientNetB0 | 293.87 | 292.30 – 353.95 |

### Detection Results (YOLOv8n)

| Split | mAP@0.5 | mAP@0.5:0.95 | F1 Score |
|-------|---------|--------------|----------|
| Valid | 0.8125 | 0.5180 | 0.954 |
| **Test** | **0.8241** | **0.5319** | **0.932** |

---

## Demo

### Classification Mode Examples

![Classification: Bird predicted correctly](reports/figures/app_screenshots/01_classification_bird.jpg "Example image - Bird predicted correctly")  
*Bird correctly classified by MobileNetV2 classifier*

![Classification: Drone with Gradiant-CAM overlay](reports/figures/app_screenshots/02_classification_drone_gradcam.jpg "Example image with Grad-CAM heatmap")  
*Drone prediction with Grad-CAM highlighting wing/propeller features*

![Classification: Custom photo upload](reports/figures/app_screenshots/03_classification_own_photo.jpg "Example image with uncertain prediction")  
*Custom photo - prediction shown with confidence*

### Detection Mode Examples

![Detection: Drone with bounding box](reports/figures/app_screenshots/04_detection_drone.jpg "YOLO detection example")  
*YOLOv8n detects drone with bounding box and confidence*

![Detection: Bird with bounding box](reports/figures/app_screenshots/05_detection_bird.jpg "YOLO detection example")  
*Bird detection with class label and confidence*

### Error Handling

![Error message for invalid file](reports/figures/app_screenshots/06_error_message.jpg "Friendly error message")  
*Non-image files show user-friendly error instead of crash*

![Limitation: Aeroplane misclassified as drone](reports/figures/app_screenshots/07_limitation_plane.jpg "Closed-set limitation example")  
*Aeroplane classified as drone (probability 0.988) - closed-set limitation*

---

## Key Findings

1. **MobileNetV2 is the best classifier**: Highest validation drone recall (0.9867), significantly outperforms Custom CNN (p=3.0e-6).
2. **Transfer learning beats training from scratch**: Custom CNN accuracy 84.2% vs MobileNetV2 98.9%.
3. **Efficiency trade-off**: MobileNetV2 3.6× faster than EfficientNetB0 while maintaining higher recall.
4. **Small object detection is challenging**: YOLO mAP 0.5:0.95 of 0.532 indicates difficulty with small/distant objects.
5. **Uncertainty band helps**: 2.8% of test images fall in [0.20, 0.80] band and should be reviewed manually.
6. **Gradiant-CAM provides interpretability**: Heatmaps show model focuses on wing shapes and propellers.

---

## Data notes

### Dataset Sizes

| Model | Training Images | Validation | Test | Total |
|-------|-----------------|------------|------|-------|
| Classification | 2,574 | 442 | 215 | 3,231 |
| Detection | 2,728 | 448 | 224 | **3,400** |

### 3400 vs 3319 Explanation

The object detection dataset contains **3,400 images**, which is **81 more** than the assignment specification of 3,319. This discrepancy arises from **81 empty-label images** (66 train, 6 valid, 9 test) — images present in the detection dataset but not in the classification dataset. These empty-label images contain valid aerial photos without any bird/drone annotations.

### Limitations

1. **Closed-set model**: Only two classes (bird, drone). In the demo screenshot (07_limitation_plane.jpg), an aeroplane is classified as drone with probability 0.988.
2. **Uncertainty band**: The band [0.20, 0.80] does not catch all uncertain predictions. Test images in band have 66.7% accuracy (vs 99.5% out of band).
3. **Near-duplicates in test set**: 9/215 test images (4.2%) are near-duplicates of training images; clean metrics exclude these.
4. **Small/distant objects**: Primary failure mode for both classification and detection.

---

## Model Selection & Results

### Validation Set Metrics (model selection)

| Model | Val Accuracy | Val Drone Recall | Val Drone F1 | Val AUC | Params | Size (MB) | Epochs | Inference (ms) | Range (ms) |
|-------|--------------|------------------|--------------|---------|--------|-----------|--------|----------------|------------|
| Custom CNN | 0.8416 | 0.8311 | 0.8359 | 0.9123 | 423,361 | 4.93 | 39 | 127.51 | 125.70 – 128.04 |
| **MobileNetV2** | **0.9887** | **0.9867** | **0.9889** | **0.9947** | 2,259,265 | 9.17 | 20 | 241.87 | 238.18 – 244.32 |
| EfficientNetB0 | 0.9796 | 0.9689 | 0.9739 | 0.9878 | 4,050,852 | 27.59 | 20 | 293.87 | 292.30 – 353.95 |

*Inference: batch=1, CPU, 5 warmup + 100 timed runs on 100 test images, median of 3 runs. Approximate; depends on the laptop and background load; the order custom CNN < MobileNetV2 < EfficientNetB0 held in every run.*

### Test Set Metrics (held-out, never used for selection)

| Model | Test Accuracy | Test Drone Recall | Test Drone F1 | Test AUC | Clean Test Acc | Clean Test Recall |
|-------|---------------|-------------------|---------------|----------|----------------|-------------------|
| Custom CNN | 0.8744 | 0.8404 | 0.8568 | 0.9396 | 0.8689 | 0.8235 |
| **MobileNetV2** | **0.9860** | **0.9787** | **0.9840** | **0.9992** | **0.9903** | **0.9882** |
| EfficientNetB0 | 0.9674 | 0.9362 | 0.9528 | 0.9776 | 0.9709 | 0.9412 |

*Clean test set = test set minus near-duplicate images (Hamming distance ≤ 5 via dhash)*

### Selection Rule

> **Highest drone recall on VALID set** → MobileNetV2 (0.9867)

Test set was **never** used for model selection or hyperparameter tuning.

---

## Uncertainty Band

- Probability in **[0.20, 0.80]** → displayed as **"Uncertain (low confidence)"** with the raw probability and which side of 0.5 it falls on
- Probability **< 0.20** → hard **Bird** verdict (high confidence)
- Probability **> 0.80** → hard **Drone** verdict (high confidence)
- **Fixed thresholds** — not tuned on validation or test data
- On VALID set: 15/442 images (3.4%) fell in the band, accuracy on those = 93.3%
- On TEST set: 6/215 images (2.8%) fell in the band, accuracy on those = 66.7%

---

## Known Limitations

1. **Closed-set model** — only two classes (bird, drone). Aeroplanes, kites, helicopters, insects, etc. are forced into one of the two classes. No "other/unknown" class exists.
2. **Test set near-duplicates** — 9/215 test images (4.2%) are near-duplicates of training images (dhash, Hamming distance ≤ 5). Clean test metrics exclude these.
3. **Small/distant objects** — main failure mode. Objects occupying very few pixels or at long range are often misclassified.
4. **Uncertainty band fixed** — [0.20, 0.80] is a hard threshold, not tuned. Images in this band should be treated as low-confidence predictions.
5. **Detection dataset mismatch** — YOLO detection dataset has 3,400 images vs 3,319 in assignment spec (81 extra = empty-label images not present in classification dataset).

---

## Dataset

| Split | Bird | Drone | Total |
|-------|------|-------|-------|
| Train | 1,287 | 1,287 | 2,574 |
| Valid | 221 | 221 | 442 |
| Test | 121 | 94 | 215 |

- **Classification**: 224×224 RGB, 0–255 input (preprocessing baked into model via `Rescaling` layer)
- **Detection**: YOLOv8 format, classes: 0=bird, 1=drone
- **Near-duplicate detection**: dhash (8×8), Hamming distance ≤ 5
  - Train-Valid pairs: 65
  - Train-Test pairs: 21

---

## Installation

```bash
# Clone repo
git clone <repo-url>
cd aerial-v2

# Create venv (Python 3.10+)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**requirements.txt** (key packages):
```
tensorflow==3.12.4
ultralytics==8.2.0
streamlit==1.37.0
opencv-python==4.10.0
numpy==1.26.4
pillow==10.3.0
scikit-learn==1.5.0
pandas==2.2.0
```

---

## Running the App

```bash
# Activate venv
venv\Scripts\activate

# Launch Streamlit (Classification + Detection modes)
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501` with two modes:
- **Classification** — upload an image, get Bird/Drone/Uncertain with Grad-CAM heatmap
- **Detection** — upload an image, get YOLOv8n bounding boxes with class labels and confidence

---

## Project Structure

```
aerial-v2/
├── app/
│   └── streamlit_app.py          # Streamlit web app (Classification + Detection)
├── src/
│   ├── make_results_table.py     # Generates comparison table
│   ├── measure_inference_all.py  # CPU inference timing script
│   ├── train_custom_cnn.py       # Custom CNN training
│   ├── train_mobilenetv2.py      # MobileNetV2 transfer learning + fine-tune
│   ├── train_efficientnetb0.py   # EfficientNetB0 transfer learning + fine-tune
│   ├── train_yolo.py             # YOLOv8n fine-tuning
│   ├── evaluate.py               # Evaluation with clean subset & McNemar tests
│   ├── gradcam.py                # Grad-CAM visualization
│   ├── yolo_eval.py              # YOLO evaluation (IoU greedy matching)
│   ├── fix_keras_compat.py       # Keras 3.12.4 compatibility (strip quantization_config)
│   └── near_dup.py               # Near-duplicate detection (dhash)
├── models/
│   ├── best_classifier.keras     # Deployment model (MobileNetV2, no optimizer)
│   ├── best_detector.pt          # YOLOv8n detection weights
│   ├── *_best.keras              # Full training checkpoints (with optimizer)
│   └── *_best_compat.keras       # Keras 3.12.4 compatible (no quantization_config)
├── reports/
│   ├── comparison.csv            # Full metrics table (Val/Test/Clean/CI/Size/Params/Time)
│   ├── inference_timings.json    # CPU inference medians
│   ├── metrics.json              # Detailed per-model metrics
│   ├── best_model_info.json      # Deployment metadata
│   ├── PROJECT_REPORT.md         # Full project report (13 sections)
│   ├── yolo_metrics_valid.csv    # YOLO validation metrics
│   ├── yolo_metrics_test.csv     # YOLO test metrics
│   └── yolo_metrics_clean_test.csv # YOLO clean test metrics
├── classification_dataset/       # Bird/Drone image splits (train/valid/test)
├── detection_dataset/            # YOLO format (images + labels)
├── tests/                        # pytest unit/integration tests
├── scratch/                      # One-off scripts (not imported elsewhere)
├── PROGRESS.md                   # Step-by-step execution log
├── PROJECT_STATE.md              # Model selection rules, metrics, status
├── requirements.txt
└── README.md
```

---

## Training & Evaluation Details

### Custom CNN
- Architecture: 3× Conv2D blocks (32→64→128 filters) + GlobalAvgPool + Dense(128) + Dropout(0.3) + Dense(1, sigmoid)
- Trained from scratch, 39 epochs, early stopping (patience=8)
- Data augmentation: rotation, zoom, horizontal flip, brightness
- Total time: 25.8 min

### MobileNetV2 (Selected)
- Backbone: ImageNet weights, frozen for head training (10 epochs), then fine-tuned (10 epochs, lr=1e-4)
- Head: GlobalAvgPool + Dense(128) + Dropout(0.3) + Dense(1, sigmoid)
- Total time: 14.9 min

### EfficientNetB0
- Backbone: ImageNet weights, frozen for head training (10 epochs), then fine-tuned (10 epochs, lr=1e-4)
- Head: same as MobileNetV2
- Total time: 15.7 min

### YOLOv8n Detection
- Fine-tuned from COCO pretrained weights
- 50 epochs, imgsz=640, batch=16
- Confidence threshold: 0.35 (selected on VALID F1)
- IoU threshold for evaluation: 0.5 (greedy matching)

### Preprocessing
- **All models contain their own preprocessing** via `Rescaling(1./255)` layer (no Lambda layers)
- App and `predict.py` feed **raw 0–255 RGB** resized to 224×224 — nothing else

---

## Statistical Significance

**McNemar's exact binomial test** (two-sided) on TEST set predictions:

| Comparison | p-value | Significant (α=0.05) |
|------------|---------|---------------------|
| MobileNetV2 vs Custom CNN | 3.0e-6 | **Yes** |
| EfficientNetB0 vs Custom CNN | 3.3e-4 | **Yes** |
| MobileNetV2 vs EfficientNetB0 | 0.289 | No |

**Wilson 95% confidence intervals** reported for all accuracy/recall metrics in `reports/comparison.csv`.

---

## Reproducibility

- **Random seeds**: TensorFlow, NumPy, Python `random` all seeded (42)
- **Keras version**: 3.12.4 (models saved without optimizer, `quantization_config` stripped for compatibility)
- **Hardware**: CPU inference timings measured on host machine (batch=1, median of 100 runs)
- **No test-set tuning**: Validation set used for all selection decisions

---

## Tools Used

- **Claude Code**: AI-assisted code generation (under author review)
- **Google Colab T4**: GPU training for transfer learning models
- **TensorFlow 2.21.0 / Keras 3.12.4**: Deep learning framework
- **Ultralytics YOLOv8 8.4.220**: Object detection model
- **Streamlit 1.37.0**: Web application frontend

---

## Development Log

- [PROGRESS.md](PROGRESS.md) — Step-by-step execution log
- [PROJECT_STATE.md](PROJECT_STATE.md) — Model selection rules, metrics, current status

---

## License

Course project — educational use only.