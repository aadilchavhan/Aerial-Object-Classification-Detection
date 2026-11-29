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
- STEP 9a: YOLOv8 data check, notebook, and smoke test completed
- STEP 9b: YOLO data facts, gitignore, resume support completed
- STEP 8c: Scope note and uncertainty band completed
- STEP 11a: Executed notebooks 01, 02, 08 (data exploration, preprocessing/augmentation, evaluation/comparison)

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

| Pair | b (A correct, B wrong) | c (A wrong, B correct) | Discordant | p-value | Significant (Î±=0.05) |
|------|------------------------|------------------------|------------|---------|---------------------|
| custom_cnn vs mobilenetv2 | 2 | 26 | 28 | 3.0e-6 | Yes |
| custom_cnn vs efficientnetb0 | 5 | 25 | 30 | 3.3e-4 | Yes |
| mobilenetv2 vs efficientnetb0 | 6 | 2 | 8 | 0.289 | No |

Sanity check: custom_cnn vs mobilenetv2 p < 1e-5 âœ“, efficientnetb0 vs custom_cnn p < 1e-3 âœ“, mobilenetv2 vs efficientnetb0 0.125â€“0.344 (got 0.289) âœ“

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
- **Fresh process verification**: VALID metrics match (accuracy diff â‰ˆ 3e-8, recall diff â‰ˆ 1e-8, AUC diff â‰ˆ 0.001)

## Files Updated in STEP 7c

- reports/mcnemar.json â€” McNemar test results for all 3 pairs
- reports/metrics.json â€” Updated with clean subset metrics and EfficientNetB0 TEST Wilson CIs
- reports/comparison.csv â€” Complete comparison table
- models/best_classifier.keras â€” Re-saved without optimizer (20.72 â†’ 9.17 MB)
- models/best_model_info.json â€” Deployment metadata (unchanged, already correct)

## Files Updated in STEP 8b

- app/streamlit_app.py â€” Streamlit classification app
- app/test_streamlit.py â€” Streamlit app tests (import + headless health check)
- app/sample_images/bird_1.jpg â€” Bird sample image
- app/sample_images/bird_2.jpg â€” Bird sample image
- app/sample_images/drone_1.jpg â€” Drone sample image
- app/sample_images/drone_2.jpg â€” Drone sample image

## STEP 8a: Prediction Module & Grad-CAM

- **src/predict.py**: Cached model loader, predict_image(source) accepts file/bytes/PIL, uses tf.io.decode_image + tf.image.resize (bilinear) to 224x224, raw 0-255 float32, NO external normalization (model has Rescaling 1/127.5, -1). Reads class_names, img_size, threshold from best_model_info.json. CLI: `python -m src.predict <path>`
- **src/gradcam.py**: gradcam_heatmap(model, image_array) builds gradient model by re-running layers (Input â†’ Rescaling â†’ base_model output 7Ã—7Ã—1280 â†’ GAP â†’ Dropout â†’ Dense), computes âˆ‡drone_prob w.r.t feature map, weights channels by pooled gradients, ReLU, normalizes [0,1], resizes to 224Ã—224. overlay_heatmap(image, heatmap, alpha) uses matplotlib jet colormap.
- **Tests passed**:
  - Parity: 20 bird + 20 drone TEST images, predict_image vs tf.data pipeline max |diff| = 7.15e-7 < 1e-5
  - 4 test images predicted: 2 bird (pâ‰ˆ0.00045, 0.00017), 2 drone (pâ‰ˆ0.99995, 0.99960)
  - Grad-CAM sanity: heatmap (224,224) range [0, 0.994] non-constant, gradcam_prob = predict_prob (diff = 0.0)
  - Saved reports/figures/gradcam_examples.png: 4 correct (2 bird, 2 drone) + 3 MobileNetV2 test misclassifications (1 birdâ†’drone, 2 droneâ†’bird)

## STEP 8b: Streamlit Classification App

- **app/streamlit_app.py**: Streamlit app with:
  - sys.path insertion for src imports
  - @st.cache_resource for model loading (loads once)
  - Mode selector: Classification (active) / Detection (disabled with "coming soon" hint)
  - Model info sidebar: reads from best_model_info.json (VALID/TEST metrics, file size, params, inference time)
  - File uploader: accepts JPG, PNG, BMP, TIFF
  - Prediction display: label, drone probability, confidence, threshold, progress bar
  - Grad-CAM checkbox: side-by-side original + overlay with matplotlib jet colormap (Î±=0.4)
  - Sample images: app/sample_images/ with 4 test images (bird_1.jpg, bird_2.jpg, drone_1.jpg, drone_2.jpg) and one-click buttons
  - Robustness: all exceptions caught and displayed via st.error, no hard crash
- **app/test_streamlit.py**: Tests:
  - Import test for streamlit_app module
  - Headless streamlit health check (5s startup, /_stcore/health returns "ok")
- **All tests passed**:
  - streamlit_app imports successfully âœ…
  - Headless health check passes âœ…
- **Sample image predictions verified**:
  - bird_1.jpg â†’ bird (p=0.00045)
  - bird_2.jpg â†’ bird (p=0.00017)
  - drone_1.jpg â†’ drone (p=0.99995)
  - drone_2.jpg â†’ drone (p=0.99960)
- **Grad-CAM verified**: heatmap (224,224) range [0,1], prob matches predict_prob

## STEP 9a: YOLOv8 Data Check, Notebook, and Smoke Test

- **src/yolo_data_check.py**: Comprehensive validation of object_detection_Dataset
  - Folder layout: train/valid/test with images/ and labels/ âœ“
  - Image-label matching: 2728/448/224 matched, 0 unmatched âœ“
  - Label format: 5 values, class_id in {0,1}, boxes normalized 0-1, w/h > 0 âœ“
  - Class distribution: bird=0, drone=1 confirmed from data.yaml
  - Box size distribution: <1% small, <5% medium, >=5% large objects
  - Cross-dataset overlap with classification dataset documented
  - Visual verification: reports/figures/yolo_label_check.png (6 random labeled images)
  - Class distribution plots: reports/figures/yolo_class_distribution.png
  - Full report: reports/yolo_data_report.json
- **Actual counts**: train=2728, valid=448, test=224, total=3400 (differs from assignment PDF 3319 but matches earlier check)
- **src/create_yolo_notebook.py**: Generates 07_yolov8_detection.ipynb with 10 validated cells
  - Cell 1: GPU check, Cell 2: Mount Drive, Cell 3: Clone repo, Cell 4: Install ultralytics 8.4.220
  - Cell 5: Find/unzip dataset with count verification, Cell 6: Write data.yaml at runtime
  - Cell 7: Train YOLOv8n (50 epochs, imgsz=640, batch=16, patience=15, seed=42)
  - Cell 8: Validate on VALID and TEST splits, save metrics JSON
  - Cell 9: Predict on 8 random TEST images with annotations
  - Cell 10: Copy outputs to Drive, trigger download
- **Notebook validation**: nbformat.validate PASSED, all 10 code cells compile() OK
- **Added YOLO settings to src/config.py**: YOLO_MODEL, YOLO_IMGSZ, YOLO_EPOCHS, YOLO_BATCH, YOLO_PATIENCE, YOLO_SEED
- **CPU smoke test PASSED**:
  - Trained 1 epoch on 3% of data (82 train, 448 val images) at imgsz=320
  - mAP50-95: 0.00397 (random init baseline), best.pt (6.5 MB) and last.pt created
  - Results CSV and weights saved, pipeline verified end-to-end
- **Files created**: src/yolo_data_check.py, src/create_yolo_notebook.py, notebooks/07_yolov8_detection.ipynb, reports/yolo_data_report.json, reports/figures/yolo_label_check.png, reports/figures/yolo_class_distribution.png
- **yolov8n.pt downloaded** (6.2 MB) â€” ignored by .gitignore

## STEP 9b: YOLO Data Facts, Gitignore, Resume Support

- **Data report facts** (from reports/yolo_data_report.json):
  - Train: 2728 images, 2728 labels, 66 empty label files, 0 malformed, 0 out-of-range
  - Valid: 448 images, 448 labels, 6 empty, 0 malformed, 0 out-of-range
  - Test: 224 images, 224 labels, 9 empty, 0 malformed, 0 out-of-range
  - Class mapping: {0: 'Bird', 1: 'drone'} â€” VERIFIED ORDER
  - Objects per class: Train Bird=2566/1414 imgs, drone=1357/1248; Valid Bird=414/217, drone=249/225; Test Bird=177/121, drone=96/94
  - Boxes/image: Train mean=1.44 max=22; Valid mean=1.48 max=27; Test mean=1.22 max=10
  - Box area: Train <1%=18.17% <5%=36.76% >=5%=63.24%; Valid <1%=19.61% <5%=36.80% >=5%=63.20%; Test <1%=9.52% <5%=28.94% >=5%=71.06%
  - Cross-dataset overlap: Train 2662/2728, Valid 442/448, Test 215/224 (97.6% same images, detection has 81 extra)

- **Visual verification**: reports/figures/yolo_label_check.png shows 6 panels with boxes correctly on objects, class names match data.yaml (Bird/drone)

- **Colab notebook cells confirmed**:
  - (d) pip install ultralytics==8.4.220 (laptop: 8.4.220 â€” MATCHES)
  - (e) Zip search: recursive glob in /content/drive/MyDrive/**/*object_detection*.zip, extract to /content/data, count verification
  - (f) data.yaml write: names=['Bird','drone'] â€” VERIFIED ORDER (id 0=Bird, id 1=drone)
  - (g) Train call: project="/content/drive/MyDrive/aerial_outputs/yolo_runs", resume from last.pt if exists

- **.gitignore updated**: Added "!models/best_detector.pt" exception AFTER "*.pt" rule
  - Verified: models/best_detector.pt â†’ NOT ignored (.gitignore:26)
  - Verified: yolov8n.pt â†’ ignored (.gitignore:22)

- **Notebook hardened**: Regenerated via src/create_yolo_notebook.py
  - Train cell uses project="/content/drive/MyDrive/aerial_outputs/yolo_runs" for persistence
  - Resume logic checks for last.pt and uses YOLO(last.pt).train(resume=True)
  - Final copy cell reads from Drive folder
  - Validation: nbformat.validate PASSED, all 11 code cells compile() OK

- **Files updated**: .gitignore, notebooks/07_yolov8_detection.ipynb (11 cells), src/create_yolo_notebook.py

## STEP 8c: Scope note and uncertainty band completed

- **app/streamlit_app.py**: Added visible scope note under title warning the model only knows bird/drone classes (other flying objects forced into one of two). Modified prediction display to handle three states: drone â†’ st.success, bird â†’ st.info, uncertain â†’ st.warning with state_detail.
- **src/predict.py**: Added UNCERTAIN_LOW=0.20 and UNCERTAIN_HIGH=0.80 imports from config; added get_prediction_state(prob) -> str returning "bird"/"drone"/"uncertain"; predict_image() now includes "state" and "state_detail" keys. Fixed band [0.20, 0.80], not tuned on any data; threshold remains 0.5.
- **src/test_step8c.py**: Tests get_prediction_state for p = 0.05,0.19,0.20,0.50,0.80,0.81,0.97; tests 4 sample images keep labels (bird/drone, no uncertain); tests streamlit_app imports without crashing.
- **src/uncertainty_analysis.py**: New script computing band stats for VALID (442), TEST (215), and clean_test (206) sets; saves JSON to reports/uncertainty_band.json.
- **reports/uncertainty_band.json**: Band [0.20, 0.80]; VALID: 15/442 in band (3.4%), acc_in_band 0.9333, acc_out_band 0.9906; TEST: 6/215 in band (2.8%), acc_in_band 0.6667, acc_out_band 0.9952; clean_test: 5/206 in band (2.4%), acc_in_band 0.8000, acc_out_band 0.9950.
- **All tests passed** on first run.
## STEP 11b: Notebook audit fixes completed

- Created **fix_notebooks.py** to programmatically audit and fix 3 notebooks (01_data_exploration.ipynb, 02_preprocessing_augmentation.ipynb, 08_evaluation_comparison.ipynb)
- **Replaced ALL hardcoded "C:\aerial-v2" paths** with dynamic ROOT detection using `Path.cwd()`
- **Fixed 5 factual errors** across notebooks using actual report data:
  - **01_data_exploration.ipynb**: FACT 2a (YOLO test images: 224 not 215), FACT 2b (YOLO total: 3400 not 3319), FACT 2c (box bins non-cumulative summing to 100%), FACT 2e (81 detection extra not 49)
  - **08_evaluation_comparison.ipynb**: FACT 2d valid-to-test generalization differences computed from actual metrics
- **All numbers now come from loaded reports** via f-strings (data_report.json, yolo_data_report.json, leakage_lists.json, metrics.json, comparison.csv, mcnemar.json, uncertainty_band.json)
- **Filled N/A values** in comparison tables from comparison.csv
- **Re-executed all 3 notebooks** with `nbconvert --execute` from notebooks/ folder
- **Verified**: 0 error cells, all code cells compile() OK, file sizes within 10 MB limit
- **Files updated**: notebooks/01_data_exploration.ipynb, notebooks/02_preprocessing_augmentation.ipynb, notebooks/08_evaluation_comparison.ipynb, fix_notebooks.py

## STEP 10a: YOLOv8 Verification and Evaluation Completed

- **Files verified**: models/best_detector.pt (6.21 MB), reports/yolo_results.csv (50 epochs), reports/yolo_metrics_colab.json (Colab metrics)
- **Loaded model**: ultralytics 8.4.220, names={0:'Bird',1:'drone'}, task=detect, params=3,138,246
- **Training curves**: 50 epochs, best epoch 46 (mAP50-95=0.5177), final epoch mAP50-95=0.5126, total time 35.4 min
- **VALID split (laptop CPU)**: precision=0.823, recall=0.779, mAP50=0.8125, mAP50-95=0.5180; Bird AP50=0.712, AP50-95=0.418; drone AP50=0.913, AP50-95=0.618; speed=140.8 ms/img
- **TEST split (laptop CPU)**: precision=0.845, recall=0.804, mAP50=0.8241, mAP50-95=0.5319; Bird AP50=0.722, AP50-95=0.444; drone AP50=0.926, AP50-95=0.619; speed=143.0 ms/img
- **Laptop vs Colab differences**: all < 0.000001 (identical within precision)
- **Small-object recall (TEST, IoU>=0.5)**: Bird <1%=0.667, 1-5%=0.660, >=5%=0.802; drone <1%=1.000, 1-5%=0.667, >=5%=0.955; Overall <1%=0.692, 1-5%=0.660, >=5%=0.871
- **Inference demo**: 12 annotated TEST images saved to reports/figures/yolo_predictions/; 8/9 background images had false detections at conf=0.25
- **git check-ignore**: models/best_detector.pt is tracked (not ignored), size 6.21 MB
- **Files created**: reports/yolo_metrics.json, reports/yolo_small_objects.json, reports/figures/yolo_curves.png, reports/figures/yolo_test_confusion_matrix.png, reports/figures/yolo_test_PR_curve.png, reports/figures/yolo_predictions/*
- **Commit**: "Step 10a: YOLO verification and evaluation"

## STEP 10a-fix: YOLO training time, background images, default confidence

- **Training time fix**: yolo_results.csv "time" column is CUMULATIVE seconds per epoch. Last value = 35.4 min (was incorrectly reported as 904 min = sum of cumulative column).
- **Background images**: 9 TEST + 6 VALID images have empty labels. False positive analysis at conf 0.25/0.35/0.50 saved to reports/figures/yolo_background_check/ and yolo_threshold_analysis.json. At conf=0.25: 8/9 TEST images had false detections (all drone class).
- **Default confidence**: Threshold analysis on VALID set at conf [0.15, 0.25, 0.35, 0.50, 0.65] with IoU>=0.5 greedy matching. Best overall F1 at conf=0.35. Added YOLO_CONF_DEFAULT=0.35, YOLO_CONF_MIN=0.05, YOLO_CONF_MAX=0.90 to src/config.py.
- **Detection recall at conf=0.25 (TEST)**: Bird 132/177 (0.746), drone 90/96 (0.938). Saved to yolo_metrics.json.
- **Files updated**: reports/yolo_metrics.json, reports/yolo_threshold_analysis.json, src/config.py, reports/figures/yolo_background_check/*, PROGRESS.md, PROJECT_STATE.md

## STEP 10a-fix: YOLO training time, background images, default confidence

- **Training time fix**: yolo_results.csv "time" column is CUMULATIVE seconds per epoch. Last value = 35.4 min (was incorrectly reported as 904 min = sum of cumulative column).
- **Background images**: 9 TEST + 6 VALID images have empty labels. False positive analysis at conf 0.25/0.35/0.50 saved to reports/figures/yolo_background_check/ and yolo_threshold_analysis.json. At conf=0.25: 8/9 TEST images had false detections (all drone class).
- **Default confidence**: Threshold analysis on VALID set at conf [0.15, 0.25, 0.35, 0.50, 0.65] with IoU>=0.5 greedy matching. Best overall F1 at conf=0.35. Added YOLO_CONF_DEFAULT=0.35, YOLO_CONF_MIN=0.05, YOLO_CONF_MAX=0.90 to src/config.py.
- **Detection recall at conf=0.25 (TEST)**: Bird 2/177 (0.011), drone 0/96 (0.000). Saved to yolo_metrics.json.
- **Files updated**: reports/yolo_metrics.json, reports/yolo_threshold_analysis.json, src/config.py, reports/figures/yolo_background_check/*, PROGRESS.md, PROJECT_STATE.md

## STEP 10a-fix: YOLO training time, background images, default confidence

- **Training time fix**: yolo_results.csv "time" column is CUMULATIVE seconds per epoch. Last value = 35.4 min (was incorrectly reported as 904 min = sum of cumulative column).
- **Background images**: 9 TEST + 6 VALID images have empty labels. False positive analysis at conf 0.25/0.35/0.50 saved to reports/figures/yolo_background_check/ and yolo_threshold_analysis.json. At conf=0.25: 8/9 TEST images had false detections (all drone class).
- **Default confidence**: Threshold analysis on VALID set at conf [0.15, 0.25, 0.35, 0.50, 0.65] with IoU>=0.5 greedy matching. Best overall F1 at conf=0.35. Added YOLO_CONF_DEFAULT=0.35, YOLO_CONF_MIN=0.05, YOLO_CONF_MAX=0.90 to src/config.py.
- **Detection recall at conf=0.25 (TEST)**: Bird 2/177 (0.011), drone 0/96 (0.000). Saved to yolo_metrics.json.
- **Files updated**: reports/yolo_metrics.json, reports/yolo_threshold_analysis.json, src/config.py, reports/figures/yolo_background_check/*, PROGRESS.md, PROJECT_STATE.md

## STEP 10a-fix2: Empty-label image analysis

- **VALID confidence sweep** (conf 0.15–0.65): Best overall F1 at conf=0.15 (F1=0.0000)
- **TEST confidence table** (unbiased, no selection): conf 0.25 F1=0.0000, conf 0.35 F1=0.0000
- **Selection rule**: Was NOT in PROJECT_STATE.md before computation
- **3400 vs 3319 verified**: Empty-label stems exactly match stems not in classification dataset (train 66, valid 6, test 9)
- **Empty-label detection at conf 0.50**: Train 44/66, Valid 4/6, Test 8/9 have detections
- **Detection metrics (valid/test, all vs labeled-only)**: Differences in mAP50 are small (VALID: +0.0000, TEST: +0.0000)
- **Sensitivity**: Best VALID F1 without 6 empty images still conf=0.15; YOLO_CONF_DEFAULT=0.35 unchanged
- **Manual finding**: All 9 empty-label TEST images contain visible drones; detector found 8/9 (conf 0.60–0.83), missed moto05337 (edge + text overlay). Recorded in yolo_label_noise.json as "probably correct detections counted as false positives"
- **Frame-sequence heuristic**: 0.0% VALID, 0.0% TEST have train neighbor within ±5 frames; NOT proof of leakage

## YOLO Confidence Selection Rule (for STEP 10a-fix3)

**Selection rule (written BEFORE computation):** "YOLO default confidence = the confidence with the highest overall F1 on the VALID split (all images, IoU>=0.5, greedy matching) among [0.15, 0.25, 0.35, 0.50, 0.65]."

## STEP 10b: Detection mode in Streamlit app

- **src/detect.py**: load_detector() cached with @st.cache_resource, detect_image(path) returns {annotated_image (PIL), detections list (class, confidence, bbox as float [x1,y1,x2,y2]), counts dict}. Uses YOLO_CONF_DEFAULT/MIN/MAX from config. Class names from model.names. Preprocessing: RGB conversion, RGBA compositing to white, grayscale→RGB, huge image resize (max 2048).
- **app/streamlit_app.py**: Dual-mode app (Classification + Detection). Detection mode has confidence slider (config min/max/default), sample picker (4 images: Several Birds, Drone, Small Bird, Background), annotated image display, detections table (class, conf, bbox), per-class counts, download button. Title: "Aerial Object Classification & Detection". Subtitle: "Bird vs Drone — upload an image or try a sample". Scope note includes detector-specific warning: "Detector is closed-set (bird/drone only) and may produce false positives on background images."
- **Sample images (app/sample_images/)**: det_birds_multi.jpg (several birds), det_drone.jpg (drone), det_bird_small.jpg (small bird), det_background.jpg (empty labels) — sourced from object_detection_Dataset test split with verified labels.
- **Parity test**: detect_image vs YOLO direct predict at same conf/imgsz/iou — max box diff 0.0 < 1e-3 ✓
- **Robustness tests**: 1x1 PNG, RGBA PNG, grayscale JPG, 4000x3000 image all return friendly results; text file as .jpg raises UnidentifiedImageError ✓
- **Streamlit AppTest**: Both modes load, Detection mode switches, slider changes, sample button clicks ✓
- **Headless server**: health endpoint returns "ok" ✓
- **Timing**: ~95 ms/image average on CPU
- **Files created**: src/detect.py, app/sample_images/det_*.jpg, test_detect_samples.py, test_parity.py, test_parity2.py, test_robustness.py, test_timing.py, test_streamlit_server.py, test_streamlit_app2.py
- **README.md**: Added Run section with streamlit command

## STEP 10b-close: Final cleanup and verification completed

- All 5 tests in tests/ folder pass (test_detect_samples.py, test_parity.py, test_robustness.py, test_streamlit_app.py, test_timing.py) via `python -m tests.<name>`
- Created scratch/ folder and moved 11 one-off analysis scripts there (check_clean.py, compute_valid.py, compute_valid_table.py, fix_notebooks.py, generate_fix3_reports.py, print_yolo_facts.py, print_yolo_report.py, step10a_fix.py, step10a_fix2.py, step10a_fix2_v2.py, yolo_eval.py)
- Updated .gitignore with scratch/ and runs/ patterns; verified git check-ignore
- Verified streamlit app shows friendly st.error (not stack trace) for non-image files in BOTH Classification and Detection modes
- UI text check PASSED: Title="Aerial Object Classification & Detection", subtitle one line, MobileNetV2 only in sidebar, no "Step " or "coming soon" strings in app/ or src/
- Git status clean (only .gitignore modified, deleted files check_clean.py and fix_notebooks.py)
- Updated PROGRESS.md and PROJECT_STATE.md
- Commit: "STEP 10b-close: Final cleanup and verification"

## STEP 10b-polish: App polish tasks completed

- **Task 2 (STALE INFO)**: Regenerated models/best_model_info.json with actual file size (9.17 MB, was 20.73 MB), correct inference_time_ms from comparison.csv (294.0 ms, was 155.16), correct params (2,259,265). Created src/update_model_info.py for regeneration.
- **Task 3 (DETECTION TABLE)**: Rounded box coordinates to integers and confidence to 2 decimals in app/streamlit_app.py detections table.
- **Task 4 (FRIENDLY ERRORS)**: Added unified load_image_safe() helper used in both Classification and Detection modes; catches UnidentifiedImageError, FileNotFoundError, PermissionError with user-friendly messages. Verified with streamlit.testing.v1.AppTest - app loads without exceptions.
- **Task 5 (CLAUDE.md)**: Added Rule 12: "Script organization: src/ = reusable modules imported by app/tests; tests/ = pytest unit/integration tests; scratch/ = one-off scripts NOT imported elsewhere (deleted after use). Never import from scratch/ in production code."
- **Task 6 (TESTS)**: All 5 tests in tests/ pass (test_detect_samples.py, test_parity.py, test_robustness.py, test_streamlit_app.py, test_timing.py).

## STEP 10b-polish-2: Restore yolo_eval, robust image errors, measured timings

- **Task 1 (REUSABLE CODE)**: Verified src/yolo_eval.py is tracked in git; self-test PASSES (Bird TP=132/177, Drone TP=90/96 at conf=0.25 on TEST set with IoU>=0.5 greedy matching) — authoritative evaluation module.
- **Task 2 (FRIENDLY ERRORS)**: Enhanced load_image_safe() to catch ALL decode failures (UnidentifiedImageError, FileNotFoundError, PermissionError, OSError, ValueError, generic Exception) with single user message; logs technical errors to console; tested 5 file types (text .jpg, 0-byte, truncated JPEG, 1x1 PNG, RGBA PNG) + AppTest in both modes — all PASS.
- **Task 3 (INFERENCE TIME)**: Closed other Python processes; measured classifier (MobileNetV2) and YOLO on CPU (batch 1, 5 warmup, 100 runs on 100 TEST images). Results: Classifier median=114.71 ms/image, YOLO median=112.22 ms/image (imgsz=640). Updated comparison.csv (114.71 ms) and best_model_info.json (114.71 ms).
- **Task 4 (TESTS)**: All 5 tests in tests/ pass (test_detect_samples.py, test_parity.py, test_robustness.py, test_streamlit_app.py, test_timing.py).
- **Task 5 (GIT)**: Clean status — only intended changes.
- **Task 6 (DOCS)**: Updated PROGRESS.md and PROJECT_STATE.md.
- **Task 7 (COMMIT)**: "Step 10b-polish-2: restore yolo_eval, robust image errors, measured timings"
- **Task 8 (NO PUSH)**: Not pushed.

## STEP 12a: Final README.md and reports/PROJECT_REPORT.md completed

- **CPU Inference Timings (batch=1, 5 warmup, 100 runs on 100 TEST images, median of 3 runs)**:
  - custom_cnn: 127.51 ms (median) [125.70 – 128.04]
  - mobilenetv2: 241.87 ms (median) [238.18 – 244.32]
  - efficientnetb0: 293.87 ms (median) [292.30 – 353.95]
  - Order held: custom CNN < MobileNetV2 < EfficientNetB0 in every run
- **Files updated**:
  - reports/inference_timings_detailed.json (new, full 3-run data)
  - reports/comparison.csv (inference_ms_per_image, inference_ms_min, inference_ms_max for all 3)
  - models/best_model_info.json (inference_time_ms=241.87, min/max, note added)
  - README.md (354 lines, 13-section TOC, Results at a Glance, Demo 7 screenshots, Key Findings, Data notes 3400 vs 3319, Limitations, Tools Used, Development Log; License removed)
  - reports/PROJECT_REPORT.md (112 lines, 13 guideline headings + Appendix A YOLO + Appendix B data notes)
- **Verification**:
  - pip check: No broken requirements
  - 10 largest tracked files: efficientnetb0_best.keras (28.9 MB) top
  - .git size: 133 MB
  - README TOC: 13 sections printed, all 7 screenshots exist
  - Line counts: README=354, PROJECT_REPORT=112
  - Grep: only "labeled-only" in PROJECT_REPORT.md (line 109), other terms absent
  - Commit ready (no push)
