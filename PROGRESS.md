STEP 1: Project setup completed
- Created venv at C:\aerial-v2\venv using Python 3.10
- Installed TensorFlow 2.21.0, Keras 3.12.4, numpy, pandas, matplotlib, seaborn, scikit-learn, pillow, opencv-python-headless, imagehash, streamlit, ultralytics, jupyter
- Saved pinned requirements to requirements.txt
- Created folders: src, notebooks, models, reports/figures, app, logs
- Added .gitignore (venv/, datasets/, __pycache__/, logs/, *.log, note for model files >90MB)
- Created src/config.py with paths, IMG_SIZE=(224,224), BATCH_SIZE=32, SEED=42, CLASS_NAMES=["bird","drone"]
- Initialized git, set user.name="aadilchavhan", user.email="aadilchauhan42@gmail.com"
- First commit "Project setup" (bee1c1c)
- Python 3.10.0, TensorFlow 2.21.0, Keras 3.12.4, GPU visible: False
- Folder tree (2 levels): app/, logs/, models/, notebooks/, reports/figures/, src/

Git identity fix applied
- git config user.name "aadilchavhan", user.email "aadilchauhan42@gmail.com"
- Amended commit with correct author: 9cf0ab1
- Verified: git log -1 --format="%an <%ae> | %s" → aadilchavhan <aadilchauhan42@gmail.com> | Project setup

STEP 2: Dataset check completed
- Verified datasets exist: classification_dataset (train/valid/test with bird/drone), object_detection_Dataset (train/valid/test)
- Created src/data_check.py with full verification logic
- Counts match expected exactly: train bird 1414/drone 1248, valid 217/225, test 121/94
- Class weights (train): bird=0.94, drone=1.07
- Corrupt files: 0
- Exact duplicates (MD5): 0 groups
- Near duplicates (dhash, Hamming <= 5): train-valid 65 pairs, train-test 21 pairs
- Test images with near-duplicate in train: 9/215 = 4.2% (< 5% threshold, OK to proceed)
- All images 416x416, 3 channels
- Plots saved: class_distribution.png, sample_images.png, leakage_examples.png
- Report saved: reports/data_report.json

STEP 2b: Leakage lists saved
- Updated src/data_check.py to save reports/leakage_lists.json
- Distinct test images affected: 9/215 = 4.2%
- Distinct valid images affected: 32/442 = 7.2%
- Near-duplicate pairs with different class labels: 5 (all train-valid, 0 train-test)
- Files in reports/: data_report.json (31KB), leakage_lists.json (35KB)
- Files in reports/figures/: class_distribution.png (39KB), sample_images.png (1.8MB), leakage_examples.png (1.4MB)

STEP 3: Data pipeline and augmentation completed
- Updated src/config.py: DATA_ROOT configurable via AERIAL_DATA env var
- Created src/data_loader.py: tf.data datasets from image_dataset_from_directory, raw float32 0-255, cache/prefetch
- Created src/augmentation.py: Sequential with flip, rotation (~20°), zoom (±20%), translation (±10%, acts as random crop), brightness (±20%), fill_mode="reflect"
- Created src/check_pipeline.py and verified:
  - Dataset sizes: train=2662, valid=442, test=215 ✓
  - Batch dtype: float32, shape: (32,224,224,3), pixel range: [0, 255] ✓
  - Labels: float32, binary (0=bird, 1=drone) ✓
  - Valid/test identical across two passes (no augment, no shuffle) ✓
  - Train augmented batches differ across passes ✓
  - Class weights: bird=0.941, drone=1.067 (matches expected) ✓
- Saved reports/figures/augmentation_examples.png (4 originals × 3 augmented each)

STEP 4: Custom CNN code and Colab notebook completed
- Created src/models.py: build_custom_cnn() with Input(224,224,3) -> Rescaling(1/255) inside model -> 4 Conv blocks (32,64,128,256) with BN, MaxPool, Dropout(0.25) -> GAP -> Dense(128) -> Dropout(0.5) -> Dense(1,sigmoid). Total params: 423,361. All serializable layers, no Lambda.
- Created src/train.py: train_model() with Adam 1e-3, binary_crossentropy, metrics (acc, precision, recall, AUC), train-only augmentation via map, class_weight, EarlyStopping(patience 10), ModelCheckpoint(best), ReduceLROnPlateau(patience 4, factor 0.2). Saves history JSON and curves PNG. Sets keras seed.
- Created notebooks/04_custom_cnn.ipynb (10 cells, nbformat validated): GPU check, Drive mount, git clone, dataset unzip/verify, AERIAL_DATA env, model summary, train 50 epochs, best epoch metrics (val only), copy outputs to Drive + files.download.
- Smoke test PASSED: model builds, one batch forward pass (output shape (32,1), range [0.495,0.498]), save/load identical predictions (max diff = 0.0 < 1e-5).
- git check-ignore: models/custom_cnn_best.keras and reports/custom_cnn_history.json are NOT ignored (exit code 1 = not ignored).
- Notebook: 10 cells, validation PASSED.