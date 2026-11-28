"""
Create the Colab notebook for MobileNetV2 programmatically using nbformat.
Validates the notebook after creation.
"""
import nbformat as nbf
from nbformat.validator import validate
from pathlib import Path

nb = nbf.v4.new_notebook()

# Cell 1: Title
nb.cells.append(nbf.v4.new_markdown_cell("## Colab Setup for MobileNetV2 Transfer Learning"))

# Cell 2: Check GPU
nb.cells.append(nbf.v4.new_code_cell("""# Check GPU availability
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"GPU available: {gpus}")
else:
    print("⚠️  WARNING: No GPU detected! Training will be slow on CPU.")"""))

# Cell 3: Mount Google Drive
nb.cells.append(nbf.v4.new_code_cell("""# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')"""))

# Cell 4: Clone repo
nb.cells.append(nbf.v4.new_code_cell("""# Clone repository
import os
os.chdir('/content')
!git clone https://github.com/aadilchavhan/Aerial-Object-Classification-Detection
os.chdir('/content/Aerial-Object-Classification-Detection')
print(f"Working in: {os.getcwd()}")"""))

# Cell 5: Find and unzip dataset
nb.cells.append(nbf.v4.new_code_cell("""# Find and unzip classification_dataset
import glob
import zipfile
import shutil
from pathlib import Path

# Search recursively for classification_dataset zip
zip_pattern = "/content/drive/MyDrive/**/*classification_dataset*.zip"
zip_files = glob.glob(zip_pattern, recursive=True)

if not zip_files:
    print("ERROR: No classification_dataset zip found in Google Drive!")
else:
    zip_path = zip_files[0]
    print(f"Found zip: {zip_path}")

    # Unzip to /content/data
    data_dir = Path("/content/data")
    if data_dir.exists():
        shutil.rmtree(data_dir)
    data_dir.mkdir(parents=True)

    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(data_dir)

    # Check structure and fix if nested
    classif_dir = data_dir / "classification_dataset"
    if not classif_dir.exists():
        # Look for nested folder
        subdirs = list(data_dir.iterdir())
        if len(subdirs) == 1 and subdirs[0].is_dir():
            # Move contents up
            nested = subdirs[0]
            for item in nested.iterdir():
                shutil.move(str(item), str(data_dir / item.name))
            nested.rmdir()
        classif_dir = data_dir / "classification_dataset"

    # Verify splits exist
    for split in ['train', 'valid', 'test']:
        split_path = classif_dir / split
        if split_path.exists():
            classes = list(split_path.iterdir())
            print(f"  {split}: {classes}")
        else:
            print(f"  {split}: MISSING!")

    print(f"\nDataset root: {data_dir}")
    print(f"Classification dir: {classif_dir}")"""))

# Cell 6: Set env var and verify counts
nb.cells.append(nbf.v4.new_code_cell("""# Set AERIAL_DATA and verify image counts
import os
os.environ["AERIAL_DATA"] = "/content/data"
print(f"AERIAL_DATA = {os.environ['AERIAL_DATA']}")

import sys
sys.path.insert(0, '/content/Aerial-Object-Classification-Detection')

from src.config import CLASSIFICATION_DATA_DIR, CLASS_NAMES
from pathlib import Path

for split in ['train', 'valid', 'test']:
    total = 0
    split_dir = CLASSIFICATION_DATA_DIR / split
    for cls in CLASS_NAMES:
        cls_dir = split_dir / cls
        count = len(list(cls_dir.glob('*'))) if cls_dir.exists() else 0
        total += count
        print(f"  {split}/{cls}: {count}")
    print(f"  {split} total: {total}")

print(f"\nExpected: train=2662, valid=442, test=215")"""))

# Cell 7: Build model and print summary
nb.cells.append(nbf.v4.new_code_cell("""# Build MobileNetV2 model
from src.models import build_mobilenetv2
model, base = build_mobilenetv2()
model.summary()"""))

# Cell 8: Train
nb.cells.append(nbf.v4.new_code_cell("""# Train with transfer learning
from src.data_loader import get_datasets
from src.train import train_transfer

train_ds, valid_ds, test_ds = get_datasets()
print("Datasets ready")

history = train_transfer(model, base, name="mobilenetv2",
                         head_epochs=8, finetune_epochs=12,
                         train_ds=train_ds, valid_ds=valid_ds, test_ds=test_ds)"""))

# Cell 9: Print best epoch metrics
nb.cells.append(nbf.v4.new_code_cell("""# Print best epoch metrics (VALID set only)
best_epoch = history['history']['val_loss'].index(min(history['history']['val_loss']))
print(f"Epochs run: {history['epochs_run']}")
print(f"Phase boundary: {history['phase_boundary_epoch']}")
print(f"Best epoch: {best_epoch + 1}")
print(f"Best val_loss: {history['history']['val_loss'][best_epoch]:.4f}")
print(f"Val accuracy at best: {history['history']['val_accuracy'][best_epoch]:.4f}")
print(f"Val recall at best: {history['history']['val_recall'][best_epoch]:.4f}")
print(f"Val precision at best: {history['history']['val_precision'][best_epoch]:.4f}")
print(f"Val AUC at best: {history['history']['val_auc'][best_epoch]:.4f}")"""))

# Cell 10: Copy outputs to Drive
nb.cells.append(nbf.v4.new_code_cell("""# Copy outputs to Google Drive and trigger download
import shutil
from pathlib import Path

output_dir = Path("/content/drive/MyDrive/aerial_outputs")
output_dir.mkdir(parents=True, exist_ok=True)

model_src = Path("/content/Aerial-Object-Classification-Detection/models/mobilenetv2_best.keras")
hist_src = Path("/content/Aerial-Object-Classification-Detection/reports/mobilenetv2_history.json")

if model_src.exists():
    shutil.copy2(model_src, output_dir / "mobilenetv2_best.keras")
    print(f"Copied model to {output_dir / 'mobilenetv2_best.keras'}")
else:
    print(f"Model not found at {model_src}")

if hist_src.exists():
    shutil.copy2(hist_src, output_dir / "mobilenetv2_history.json")
    print(f"Copied history to {output_dir / 'mobilenetv2_history.json'}")
else:
    print(f"History not found at {hist_src}")

# Trigger downloads
from google.colab import files
if model_src.exists():
    files.download(str(model_src))
if hist_src.exists():
    files.download(str(hist_src))

print("Done!")"""))

# Write notebook
notebook_path = "C:/aerial-v2/notebooks/05_mobilenetv2.ipynb"
Path("C:/aerial-v2/notebooks").mkdir(parents=True, exist_ok=True)

with open(notebook_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"Notebook written to {notebook_path}")
print(f"Cell count: {len(nb.cells)}")

# Validate
validation_result = validate(nb)
if validation_result:
    print(f"Validation errors: {validation_result}")
else:
    print("Notebook validation: PASSED")

# Also validate by reading back
with open(notebook_path, 'r', encoding='utf-8') as f:
    nb_read = nbf.read(f, as_version=4)
validation_result2 = validate(nb_read)
if validation_result2:
    print(f"Read-back validation errors: {validation_result2}")
else:
    print("Read-back validation: PASSED")