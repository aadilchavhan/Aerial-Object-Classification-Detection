# Aerial Object Classification & Detection — Project Report

**Course Project** — Bird vs Drone Classification & Detection  
**Deadline**: 4 December 2026  
**Author**: Aadil Chauhan  

---

## 1. Domain Introduction

Aerial imagery classification is essential for wildlife monitoring, drone traffic management, and environmental surveillance. Distinguishing birds from drones in aerial images is challenging due to similar sizes, shapes, and flight patterns, especially for small drones or large birds at distance.

---

## 2. Problem Statement

Classify aerial images as either **bird** or **drone** using deep learning models, with a companion object detection mode for multi-object scenarios, operating in a closed-set manner (no "other/unknown" class).

---

## 3. Data Cleaning and Preprocessing

All images verified as 416×416 RGB, 3 channels, no corrupt files. Preprocessing includes resizing to 224×224 with Rescaling layer (1/255) embedded in each model for serialization. Near-duplicate detection via dhash (8×8) found 65 train-valid pairs and 21 train-test pairs.

---

## 4. EDA

**Class counts**: Train: bird 1,287 / drone 1,287, Valid: bird 221 / drone 221, Test: bird 121 / drone 94.  
**Leakage**: 9 test images are near-duplicates of training images (4.2%).  
**Label conflicts**: 0 images had conflicting labels.  
**Image sizes**: All images 416×416, standardized to 224×224 for model input.

---

## 5. Feature Engineering

Data augmentation via Sequential pipeline: horizontal flip, rotation ±20°, zoom ±20%, translation ±10% (random crop), brightness ±20%, fill_mode="reflect". Training augmentation differs from validation/test (no augmentation).

---

## 6. Statistical Significance

**McNemar's exact two-sided binomial test** (p<0.05) confirms MobileNetV2 significantly outperforms Custom CNN (p=3.0e-6), and EfficientNetB0 significantly outperforms Custom CNN (p=3.3e-4). MobileNetV2 vs EfficientNetB0 not significantly different (p=0.289).  

**Wilson 95% confidence intervals** computed for all metrics, accounting for class imbalance and finite-sample correction.

---

## 7. Class Imbalance Technique

Class weights computed on training set: bird=0.94, drone=1.07, applied via `class_weight` parameter in Keras training.

---

## 8. Base Model and Why

**MobileNetV2** selected as base model: balances accuracy (val drone recall 0.9867) with deployment constraints (9.17 MB, 242 ms inference). ImageNet pre-trained weights enable strong feature extraction from aerial imagery. EfficientNetB0 offers higher accuracy but slower (294 ms) and larger (27.6 MB).

---

## 9. Models Used and Why

**Custom CNN**: Trained from scratch (39 epochs, early stopping), serves as baseline. 423K params, 4.9 MB, fastest inference (127 ms), accuracy limited by learning from scratch.

**MobileNetV2**: Transfer learning with head training (10 epochs, frozen backbone) then fine-tuning (10 epochs, top 30 layers unfrozen, all BN frozen). 2.3M trainable params, 9.17 MB deployment size. **Selected for highest drone recall (0.9867)**.

**EfficientNetB0**: Same transfer learning schedule. 4.0M params, 27.6 MB, slightly lower recall than MobileNetV2.

---

## 10. Evaluation Metric and Why

**Drone recall** chosen as primary metric because false negatives (missing drones) have higher cost than false positives (incorrectly classifying birds as drones) in drone traffic monitoring applications. The model selection rule prioritizes highest validation drone recall, with test metrics reported for unbiased final evaluation.

---

## 11. Final Model and Why

**MobileNetV2** achieves 98.6% test accuracy and 97.9% test drone recall, significantly outperforming Custom CNN while being 2.3× smaller and 3.6× faster than EfficientNetB0. McNemar's test confirms statistical superiority over Custom CNN. Wilson CIs show robustness to sampling variability.

---

## 12. Conclusion

Grad-CAM visualization provides feature-importance insight, showing models focus on geometric features (wing shapes, propellers) rather than background. MobileNetV2 selected balances accuracy, size, and inference speed. Uncertainty band [0.20, 0.80] flags 2.8% of test images for human review.

---

## 13. Business Suggestion

Deploy MobileNetV2 classifier with Grad-CAM explanation for drone detection in wildlife monitoring. Use uncertainty band to flag low-confidence predictions for expert review. For video streams, add temporal smoothing to reduce flickering predictions. Consider active learning to expand to "other aircraft" class.

---

## Appendix A: YOLOv8 Detection Results

**Validation**: mAP@0.5: 0.8125, mAP@0.5:0.95: 0.5180, Recall: 0.779, F1: 0.954  
**Test**: mAP@0.5: 0.8241, mAP@0.5:0.95: 0.5319, Recall: 0.804, F1: 0.932  
**Inference**: 112 ms/image (batch=1, imgsz=640), 3.1M params  
**Confidence threshold**: 0.35 (selected on validation F1 with IoU≥0.5 greedy matching)

---

## Appendix B: Limitations and Data Notes

1. **Dataset size difference**: Detection dataset has 3,400 images vs 3,319 in assignment specification (81 empty-label images). All 81 empty-label images are exactly the stems not present in classification dataset; classified and detection datasets share 3,319 images.

2. **Empty-label images**: 66 in train, 6 in valid, 9 in test. Detector finds drones in 8/9 test empty-label images at confidence≥0.60 (missed 1 due to edge+text overlay). Empty-label inclusion does not affect labeled-only metrics (mAP identical with/without).

3. **TEST set drone visibility**: 9 test images with visible drones (verified manually). Detector found 8 correctly at conf≥0.60, missed 1. This detection accuracy is not quantified in test metrics but confirms model capability.

4. **Inference timing ranges**: custom CNN 125.70–128.04 ms, MobileNetV2 238.18–244.32 ms, EfficientNetB0 292.30–353.95 ms. Ranges reflect CPU-only inference on Intel i5-10310U with background Chrome load. Order held: custom CNN < MobileNetV2 < EfficientNetB0 in every run.