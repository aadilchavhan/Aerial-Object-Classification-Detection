# Project State: Aerial Object Classification (Bird vs Drone)

## Model Selection Rule

**The final model is chosen on the VALIDATION set ONLY.**

Selection criteria (in order of priority):
1. **Highest drone recall** on the validation set
2. **Tie-break: highest accuracy** on the validation set
3. **Tie-break: smaller file size** (deployment footprint)
4. **Tie-break: faster inference** (lower ms/image on CPU)

The TEST set is used ONLY for reporting unbiased final numbers after the model has been selected. Test set metrics must never influence the selection decision.

## Current Status

- STEP 7a: Evaluation of custom_cnn and mobilenetv2 completed
- STEP 7a-fix: Clean subset bug fixed, metrics updated, compatibility verified
- STEP 7b: Model comparison and final model selection completed
- STEP 7c: McNemar tests, clean subset metrics, deployment file size fix completed
- STEP 8a: Prediction module and Grad-CAM completed
- STEP 8b: Streamlit Classification App completed

## Validation Set Results (from STEP 7a/7b)

| Model | Val Accuracy | Val Drone Recall | Val Loss |
|-------|-------------|------------------|----------|
| custom_cnn | 0.8416 | 0.8311 | 0.3975 |
| mobilenetv2 | 0.9887 | 0.9867 | 0.0312 |
| efficientnetb0 | 0.9796 | 0.9689 | 0.0520 |

**Winner on validation: mobilenetv2** (highest drone recall: 0.9867 vs 0.9689 vs 0.8311)

## TEST Set Results (Final Unbiased Reporting)

| Model | Test Accuracy | Test Drone Recall | Test AUC |
|-------|--------------|-------------------|----------|
| custom_cnn | 0.8744 [0.823, 0.912] | 0.8404 [0.753, 0.901] | 0.9409 |
| mobilenetv2 | 0.9860 [0.960, 0.995] | 0.9787 [0.926, 0.994] | 0.9992 |
| efficientnetb0 | 0.9674 [0.934, 0.984] | 0.9362 [0.868, 0.970] | 0.9972 |

## McNemar Tests on TEST Set (Exact Two-Sided Binomial)

| Pair | b (A correct, B wrong) | c (A wrong, B correct) | Discordant | p-value | Significant (α=0.05) |
|------|------------------------|------------------------|------------|---------|---------------------|
| custom_cnn vs mobilenetv2 | 2 | 26 | 28 | 3.0e-6 | Yes |
| custom_cnn vs efficientnetb0 | 5 | 25 | 30 | 3.3e-4 | Yes |
| mobilenetv2 vs efficientnetb0 | 6 | 2 | 8 | 0.289 | No |

Sanity check: custom_cnn vs mobilenetv2 p < 1e-5 ✓, efficientnetb0 vs custom_cnn p < 1e-3 ✓, mobilenetv2 vs efficientnetb0 0.125–0.344 (got 0.289) ✓

## Clean Test Subset (206 images, 9 leaked drone images removed)

| Model | Clean Accuracy | Clean Drone Recall | Leaked Wrong |
|-------|---------------|-------------------|--------------|
| custom_cnn | 0.8689 [0.816, 0.908] | 0.8235 [0.729, 0.890] | 0/9 |
| mobilenetv2 | 0.9903 [0.965, 0.997] | 0.9882 [0.936, 0.998] | 1/9 |
| efficientnetb0 | 0.9709 [0.938, 0.987] | 0.9412 [0.870, 0.975] | 1/9 |

All 9 leaked images are drone class.

## Deployment Model

- **Selected model**: mobilenetv2 (highest VAL drone recall: 0.9867)
- **Deployment file**: models/best_classifier.keras (9.17 MB, saved without optimizer)
- **Source model**: models/mobilenetv2_best_compat.keras (20.73 MB, with optimizer)
- **Fresh process verification**: VALID metrics match (accuracy diff ≈ 3e-8, recall diff ≈ 1e-8, AUC diff ≈ 0.001)

## Files Updated in STEP 7c

- reports/mcnemar.json — McNemar test results for all 3 pairs
- reports/metrics.json — Updated with clean subset metrics and EfficientNetB0 TEST Wilson CIs
- reports/comparison.csv — Complete comparison table
- models/best_classifier.keras — Re-saved without optimizer (20.72 → 9.17 MB)
- models/best_model_info.json — Deployment metadata (unchanged, already correct)

## Files Updated in STEP 8b

- app/streamlit_app.py — Streamlit classification app
- app/test_streamlit.py — Streamlit app tests (import + headless health check)
- app/sample_images/bird_1.jpg — Bird sample image
- app/sample_images/bird_2.jpg — Bird sample image
- app/sample_images/drone_1.jpg — Drone sample image
- app/sample_images/drone_2.jpg — Drone sample image

## STEP 8a: Prediction Module & Grad-CAM

- **src/predict.py**: Cached model loader, predict_image(source) accepts file/bytes/PIL, uses tf.io.decode_image + tf.image.resize (bilinear) to 224x224, raw 0-255 float32, NO external normalization (model has Rescaling 1/127.5, -1). Reads class_names, img_size, threshold from best_model_info.json. CLI: `python -m src.predict <path>`
- **src/gradcam.py**: gradcam_heatmap(model, image_array) builds gradient model by re-running layers (Input → Rescaling → base_model output 7×7×1280 → GAP → Dropout → Dense), computes ∇drone_prob w.r.t feature map, weights channels by pooled gradients, ReLU, normalizes [0,1], resizes to 224×224. overlay_heatmap(image, heatmap, alpha) uses matplotlib jet colormap.
- **Tests passed**:
  - Parity: 20 bird + 20 drone TEST images, predict_image vs tf.data pipeline max |diff| = 7.15e-7 < 1e-5
  - 4 test images predicted: 2 bird (p≈0.00045, 0.00017), 2 drone (p≈0.99995, 0.99960)
  - Grad-CAM sanity: heatmap (224,224) range [0, 0.994] non-constant, gradcam_prob = predict_prob (diff = 0.0)
  - Saved reports/figures/gradcam_examples.png: 4 correct (2 bird, 2 drone) + 3 MobileNetV2 test misclassifications (1 bird→drone, 2 drone→bird)

## STEP 8b: Streamlit Classification App

- **app/streamlit_app.py**: Streamlit app with:
  - sys.path insertion for src imports
  - @st.cache_resource for model loading (loads once)
  - Mode selector: Classification (active) / Detection (disabled with "coming soon" hint)
  - Model info sidebar: reads from best_model_info.json (VALID/TEST metrics, file size, params, inference time)
  - File uploader: accepts JPG, PNG, BMP, TIFF
  - Prediction display: label, drone probability, confidence, threshold, progress bar
  - Grad-CAM checkbox: side-by-side original + overlay with matplotlib jet colormap (α=0.4)
  - Sample images: app/sample_images/ with 4 test images (bird_1.jpg, bird_2.jpg, drone_1.jpg, drone_2.jpg) and one-click buttons
  - Robustness: all exceptions caught and displayed via st.error, no hard crash
- **app/test_streamlit.py**: Tests:
  - Import test for streamlit_app module
  - Headless streamlit health check (5s startup, /_stcore/health returns "ok")
- **All tests passed**:
  - streamlit_app imports successfully ✅
  - Headless health check passes ✅
- **Sample image predictions verified**:
  - bird_1.jpg → bird (p=0.00045)
  - bird_2.jpg → bird (p=0.00017)
  - drone_1.jpg → drone (p=0.99995)
  - drone_2.jpg → drone (p=0.99960)
- **Grad-CAM verified**: heatmap (224,224) range [0,1], prob matches predict_prob