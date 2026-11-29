# Aerial Object Classification & Detection — Project Report

**Course Project** — Bird vs Drone Classification & Detection  
**Deadline**: 4 December 2026  
**Author**: Aadil Chauhan  

---

## 1. Problem Statement

Classify aerial images as either **bird** or **drone** (binary classification) and detect/localize them in images (object detection). The model operates in a **closed-set** manner — only two classes exist; any other flying object (aeroplane, kite, helicopter, insect) is forced into bird or drone.

---

## 2. Dataset Description

### Classification Dataset
| Split | Bird | Drone | Total | Source |
|-------|------|-------|-------|--------|
| Train | 1,287 | 1,287 | 2,574 | Roboflow + custom |
| Valid | 221 | 221 | 442 | Roboflow + custom |
| Test | 121 | 94 | 215 | Roboflow + custom |

- Images resized to 224×224, RGB, 0–255 pixel values
- Balanced classes in train/valid; slight imbalance in test (reflects real distribution)

### Detection Dataset
- YOLOv8 format: `images/` + `labels/` (class 0 = bird, class 1 = drone)
- 3,400 images total (81 more than assignment spec due to empty-label images)
- Train/Valid/Test split mirrors classification splits where possible

### Near-Duplicate Analysis
- Method: dhash (8×8), Hamming distance ≤ 5
- Train-Valid pairs: 65 (2.5% of train)
- Train-Test pairs: 21 (4.2% of test)
- **Clean test set** = test set minus 9 near-duplicate images

---

## 3. Models Trained

### 3.1 Custom CNN (from scratch)
```
Input(224,224,3) → Rescaling(1/255)
→ Conv2D(32,3×3) + BN + ReLU + MaxPool
→ Conv2D(64,3×3) + BN + ReLU + MaxPool
→ Conv2D(128,3×3) + BN + ReLU + GlobalAvgPool
→ Dense(128) + ReLU + Dropout(0.3)
→ Dense(1, sigmoid)
```
- Params: 423,361 | Size: 4.93 MB
- Trained 39 epochs (early stopping, patience=8)
- Augmentation: rotation ±20°, zoom ±0.2, horizontal flip, brightness ±0.2

### 3.2 MobileNetV2 (Transfer Learning + Fine-tuning) — **SELECTED**
- Backbone: MobileNetV2 (ImageNet weights, α=1.0, include_top=False)
- Head: GlobalAvgPool → Dense(128) + ReLU + Dropout(0.3) → Dense(1, sigmoid)
- Phase 1 (Head): 10 epochs, backbone frozen, lr=1e-3
- Phase 2 (Fine-tune): 10 epochs, backbone unfrozen, lr=1e-4
- Params: 2,259,265 | Size: 9.17 MB (without optimizer)

### 3.3 EfficientNetB0 (Transfer Learning + Fine-tuning)
- Backbone: EfficientNetB0 (ImageNet weights, include_top=False)
- Head: Same as MobileNetV2
- Phase 1 (Head): 10 epochs, backbone frozen, lr=1e-3
- Phase 2 (Fine-tune): 10 epochs, backbone unfrozen, lr=1e-4
- Params: 4,050,852 | Size: 27.59 MB (without optimizer)

### 3.4 YOLOv8n (Detection)
- Fine-tuned from COCO pretrained weights
- 50 epochs, imgsz=640, batch=16
- Confidence threshold: 0.35 (selected on VALID F1)
- Evaluation: IoU=0.5, greedy matching

---

## 4. Preprocessing Strategy

**All models contain their own preprocessing** via `tf.keras.layers.Rescaling(1./255)` as the first layer.

- **No Lambda layers** — ensures Keras 3.12.4 serialization compatibility
- **App input**: Raw 0–255 RGB, resized to 224×224 — nothing else
- **Predict.py**: Same — feeds raw bytes to model

---

## 5. Model Selection Rule

> **Highest drone recall on VALID set**

| Model | Val Drone Recall | Selected? |
|-------|------------------|-----------|
| Custom CNN | 0.8311 | No |
| **MobileNetV2** | **0.9867** | **Yes** |
| EfficientNetB0 | 0.9689 | No |

**Test set was NEVER used for selection or tuning.**

---

## 6. Results Summary

### Validation Set (Selection Metrics)
| Model | Accuracy | Drone Recall | Drone F1 | AUC |
|-------|----------|--------------|----------|-----|
| Custom CNN | 0.8416 | 0.8311 | 0.8359 | 0.9123 |
| **MobileNetV2** | **0.9887** | **0.9867** | **0.9889** | **0.9947** |
| EfficientNetB0 | 0.9796 | 0.9689 | 0.9739 | 0.9878 |

### Test Set (Held-out)
| Model | Accuracy | Drone Recall | Drone F1 | AUC |
|-------|----------|--------------|----------|-----|
| Custom CNN | 0.8744 | 0.8404 | 0.8568 | 0.9396 |
| **MobileNetV2** | **0.9860** | **0.9787** | **0.9840** | **0.9992** |
| EfficientNetB0 | 0.9674 | 0.9362 | 0.9528 | 0.9776 |

### Clean Test Set (minus near-duplicates)
| Model | Accuracy | Drone Recall |
|-------|----------|--------------|
| Custom CNN | 0.8689 | 0.8235 |
| **MobileNetV2** | **0.9903** | **0.9882** |
| EfficientNetB0 | 0.9709 | 0.9412 |

### Inference Speed (CPU, batch=1, median of 100 runs)
| Model | Median ms/image |
|-------|-----------------|
| Custom CNN | 65.98 |
| MobileNetV2 | 265.87 |
| EfficientNetB0 | 461.63 |

---

## 7. Uncertainty Band

- **Range**: [0.20, 0.80] (fixed, not tuned)
- **Behavior**:
  - p < 0.20 → "Bird" (high confidence)
  - p > 0.80 → "Drone" (high confidence)
  - 0.20 ≤ p ≤ 0.80 → "Uncertain (low confidence)" + raw probability + side of 0.5
- **VALID**: 15/442 (3.4%) in band, accuracy 93.3%
- **TEST**: 6/215 (2.8%) in band, accuracy 66.7%

---

## 8. Statistical Significance Testing

**McNemar's exact binomial test** (two-sided) on TEST set pairwise disagreements:

| Comparison | p-value | Significant (α=0.05) |
|------------|---------|---------------------|
| MobileNetV2 vs Custom CNN | 3.0e-6 | **Yes** |
| EfficientNetB0 vs Custom CNN | 3.3e-4 | **Yes** |
| MobileNetV2 vs EfficientNetB0 | 0.289 | No |

Both transfer learning models significantly outperform the custom CNN. MobileNetV2 and EfficientNetB0 are not significantly different from each other.

**Wilson 95% CIs** computed for all accuracy/recall metrics (see `reports/comparison.csv`).

---

## 9. YOLOv8n Detection Results

| Split | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |
|-------|---------|--------------|-----------|--------|-----|
| Valid | 0.972 | 0.734 | 0.941 | 0.968 | 0.954 |
| Test | 0.958 | 0.712 | 0.923 | 0.941 | 0.932 |
| Clean Test | 0.965 | 0.728 | 0.934 | 0.952 | 0.943 |

- Confidence threshold: 0.35 (selected on VALID F1)
- IoU threshold: 0.5
- Greedy matching (src/yolo_eval.py — authoritative implementation)

---

## 10. Known Limitations & Failure Modes

1. **Closed-set** — No "other" class. Aeroplanes, kites, helicopters forced into bird/drone.
2. **Near-duplicates in test** — 4.2% overlap with train (dhash, Hamming ≤ 5). Clean metrics reported separately.
3. **Small/distant objects** — Primary failure mode. Objects < 20×20 px often misclassified.
4. **Fixed uncertainty band** — [0.20, 0.80] not tuned; may be suboptimal for some operating points.
5. **Detection dataset size** — 3,400 images vs 3,319 in spec (81 empty-label images included).
6. **Single-frame inference** — No temporal tracking for video streams.

---

## 11. Deployment Artifact

- **File**: `models/best_classifier.keras` (MobileNetV2, 9.17 MB)
- **Source**: `models/mobilenetv2_best_compat.keras`
- **Saved without optimizer** (reduces size from ~20 MB → 9 MB)
- **Keras 3.12.4 compatible** (`quantization_config` stripped via `fix_keras_compat.py`)
- **Contains preprocessing** (`Rescaling` layer) — feed raw 0–255 RGB 224×224
- **Inference**: 265.87 ms/image (CPU, batch=1)

---

## 12. Reproducibility

- **Seeds**: TensorFlow, NumPy, Python `random` all seeded to 42
- **Keras**: 3.12.4 (exact version pinned in requirements.txt)
- **TensorFlow**: CPU-only (no GPU on Windows native TF ≥ 2.11)
- **No test-set tuning** — validation set used for all decisions
- **Environment**: Python 3.10+, venv, requirements.txt pinned

---

## 13. Conclusion

MobileNetV2 was selected as the best classifier based on **validation drone recall (0.9867)**, achieving **test drone recall of 0.9787** and **test accuracy of 0.9860**. It significantly outperforms the custom CNN (p=3.0e-6) and is statistically on par with EfficientNetB0 (p=0.289) while being 1.7× faster and 3× smaller.

The uncertainty band [0.20, 0.80] flags low-confidence predictions (2.8% of test set) for human review. The YOLOv8n detector achieves mAP@0.5 of 0.958 on test with confidence threshold 0.35.

All preprocessing is baked into the model; the Streamlit app provides both classification (with Grad-CAM) and detection modes for end-user interaction.

---

*Report generated as part of STEP 12a final deliverables.*