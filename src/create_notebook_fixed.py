"""
Create fixed Colab notebooks programmatically using nbformat.
Uses proper escaping for newlines in f-strings and validates syntax.
"""
import nbformat as nbf
from nbformat.validator import validate
from pathlib import Path
import py_compile
import tempfile


def make_notebook(cells, title, name):
    """Create a notebook from cell sources."""
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell(f"## Colab Setup for {title}"))

    for cell_source in cells:
        nb.cells.append(nbf.v4.new_code_cell(cell_source))

    return nb


def syntax_check_cell(source, cell_num):
    """Check if Python code compiles. Skip Colab magic (!, %)."""
    # Filter out lines starting with ! or %
    lines = source.split('\n')
    filtered_lines = [line for line in lines if not line.strip().startswith(('!', '%'))]
    filtered_source = '\n'.join(filtered_lines)

    if not filtered_source.strip():
        return True, "skipped (only magic commands)"

    try:
        compile(filtered_source, f"cell_{cell_num}", "exec")
        return True, "OK"
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} at line {e.lineno}"


def create_custom_cnn_notebook():
    """Create the custom CNN notebook with proper escaping."""
    cells = [
        # Cell 1: GPU check
        """# Check GPU availability
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"GPU available: {gpus}")
else:
    print("⚠️  WARNING: No GPU detected! Training will be slow on CPU.")""",

        # Cell 2: Mount Drive
        """# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')""",

        # Cell 3: Clone repo
        """# Clone repository
import os
os.chdir('/content')
!git clone https://github.com/aadilchavhan/Aerial-Object-Classification-Detection
os.chdir('/content/Aerial-Object-Classification-Detection')
print(f"Working in: {os.getcwd()}")""",

        # Cell 4: Find and unzip dataset (FIXED)
        """# Find and unzip classification_dataset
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

    # Robustly find or create classification_dataset with train/valid/test
    classif_dir = data_dir / "classification_dataset"
    if not classif_dir.exists():
        # Look for any folder containing train/valid/test
        for item in data_dir.iterdir():
            if item.is_dir():
                has_splits = all((item / split).exists() for split in ['train', 'valid', 'test'])
                if has_splits:
                    classif_dir = item
                    break
        # If still not found, create it by moving/symlinking
        if not classif_dir.exists():
            classif_dir = data_dir / "classification_dataset"
            classif_dir.mkdir(parents=True)
            # Move any split folders found into it
            for split in ['train', 'valid', 'test']:
                # Search in data_dir and subdirs
                for found in data_dir.rglob(split):
                    if found.is_dir() and found != classif_dir / split:
                        target = classif_dir / split
                        if target.exists():
                            shutil.rmtree(target)
                        shutil.move(str(found), str(target))
                        break

    # Verify splits exist and print counts
    for split in ['train', 'valid', 'test']:
        split_path = classif_dir / split
        if split_path.exists():
            classes = list(split_path.iterdir())
            print(f"  {split}: {[c.name for c in classes]}")
            for cls in classes:
                count = len(list(cls.glob('*')))
                print(f"    {cls.name}: {count}")
        else:
            print(f"  {split}: MISSING!")

    print(f"Dataset root: {data_dir}")
    print(f"Classification dir: {classif_dir}")""",

        # Cell 5: Set AERIAL_DATA and verify counts
        """# Set AERIAL_DATA and verify image counts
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

print(f"Expected: train=2662, valid=442, test=215")""",

        # Cell 6: Build model
        """# Build model
from src.models import build_custom_cnn
model = build_custom_cnn()
model.summary()""",

        # Cell 7: Train model
        """# Train model
from src.data_loader import get_datasets
from src.train import train_model

train_ds, valid_ds, test_ds = get_datasets()
print("Datasets ready")

history = train_model(model, name="custom_cnn", epochs=50,
                      train_ds=train_ds, valid_ds=valid_ds, test_ds=test_ds)""",

        # Cell 8: Print best epoch metrics
        """# Print best epoch metrics (VALID set only)
best_epoch = history['history']['val_loss'].index(min(history['history']['val_loss']))
print(f"Epochs run: {history['epochs_run']}")
print(f"Best epoch: {best_epoch + 1}")
print(f"Best val_loss: {history['history']['val_loss'][best_epoch]:.4f}")
print(f"Val accuracy at best: {history['history']['val_accuracy'][best_epoch]:.4f}")
print(f"Val recall at best: {history['history']['val_recall'][best_epoch]:.4f}")
print(f"Val precision at best: {history['history']['val_precision'][best_epoch]:.4f}")
print(f"Val AUC at best: {history['history']['val_auc'][best_epoch]:.4f}")""",

        # Cell 9: Copy outputs
        """# Copy outputs to Google Drive and trigger download
import shutil
from pathlib import Path

output_dir = Path("/content/drive/MyDrive/aerial_outputs")
output_dir.mkdir(parents=True, exist_ok=True)

model_src = Path("/content/Aerial-Object-Classification-Detection/models/custom_cnn_best.keras")
hist_src = Path("/content/Aerial-Object-Classification-Detection/reports/custom_cnn_history.json")

if model_src.exists():
    shutil.copy2(model_src, output_dir / "custom_cnn_best.keras")
    print(f"Copied model to {output_dir / 'custom_cnn_best.keras'}")
else:
    print(f"Model not found at {model_src}")

if hist_src.exists():
    shutil.copy2(hist_src, output_dir / "custom_cnn_history.json")
    print(f"Copied history to {output_dir / 'custom_cnn_history.json'}")
else:
    print(f"History not found at {hist_src}")

# Trigger downloads
from google.colab import files
if model_src.exists():
    files.download(str(model_src))
if hist_src.exists():
    files.download(str(hist_src))

print("Done!")""",
    ]

    return make_notebook(cells, "Custom CNN Training", "custom_cnn")


def create_mobilenetv2_notebook():
    """Create the MobileNetV2 notebook with proper escaping."""
    cells = [
        # Cell 1: GPU check
        """# Check GPU availability
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"GPU available: {gpus}")
else:
    print("⚠️  WARNING: No GPU detected! Training will be slow on CPU.")""",

        # Cell 2: Mount Drive
        """# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')""",

        # Cell 3: Clone repo
        """# Clone repository
import os
os.chdir('/content')
!git clone https://github.com/aadilchavhan/Aerial-Object-Classification-Detection
os.chdir('/content/Aerial-Object-Classification-Detection')
print(f"Working in: {os.getcwd()}")""",

        # Cell 4: Find and unzip dataset (FIXED - same as above)
        """# Find and unzip classification_dataset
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

    # Robustly find or create classification_dataset with train/valid/test
    classif_dir = data_dir / "classification_dataset"
    if not classif_dir.exists():
        # Look for any folder containing train/valid/test
        for item in data_dir.iterdir():
            if item.is_dir():
                has_splits = all((item / split).exists() for split in ['train', 'valid', 'test'])
                if has_splits:
                    classif_dir = item
                    break
        # If still not found, create it by moving/symlinking
        if not classif_dir.exists():
            classif_dir = data_dir / "classification_dataset"
            classif_dir.mkdir(parents=True)
            # Move any split folders found into it
            for split in ['train', 'valid', 'test']:
                # Search in data_dir and subdirs
                for found in data_dir.rglob(split):
                    if found.is_dir() and found != classif_dir / split:
                        target = classif_dir / split
                        if target.exists():
                            shutil.rmtree(target)
                        shutil.move(str(found), str(target))
                        break

    # Verify splits exist and print counts
    for split in ['train', 'valid', 'test']:
        split_path = classif_dir / split
        if split_path.exists():
            classes = list(split_path.iterdir())
            print(f"  {split}: {[c.name for c in classes]}")
            for cls in classes:
                count = len(list(cls.glob('*')))
                print(f"    {cls.name}: {count}")
        else:
            print(f"  {split}: MISSING!")

    print(f"Dataset root: {data_dir}")
    print(f"Classification dir: {classif_dir}")""",

        # Cell 5: Set AERIAL_DATA and verify counts
        """# Set AERIAL_DATA and verify image counts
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

print(f"Expected: train=2662, valid=442, test=215")""",

        # Cell 6: Build MobileNetV2 model
        """# Build MobileNetV2 model
from src.models import build_mobilenetv2
model, base = build_mobilenetv2()
model.summary()""",

        # Cell 7: Train with transfer learning
        """# Train with transfer learning
from src.data_loader import get_datasets
from src.train import train_transfer

train_ds, valid_ds, test_ds = get_datasets()
print("Datasets ready")

history = train_transfer(model, base, name="mobilenetv2",
                         head_epochs=8, finetune_epochs=12,
                         train_ds=train_ds, valid_ds=valid_ds, test_ds=test_ds)""",

        # Cell 8: Print best epoch metrics
        """# Print best epoch metrics (VALID set only)
best_epoch = history['history']['val_loss'].index(min(history['history']['val_loss']))
print(f"Epochs run: {history['epochs_run']}")
print(f"Phase boundary: {history['phase_boundary_epoch']}")
print(f"Best epoch: {best_epoch + 1}")
print(f"Best val_loss: {history['history']['val_loss'][best_epoch]:.4f}")
print(f"Val accuracy at best: {history['history']['val_accuracy'][best_epoch]:.4f}")
print(f"Val recall at best: {history['history']['val_recall'][best_epoch]:.4f}")
print(f"Val precision at best: {history['history']['val_precision'][best_epoch]:.4f}")
print(f"Val AUC at best: {history['history']['val_auc'][best_epoch]:.4f}")""",

        # Cell 9: Copy outputs
        """# Copy outputs to Google Drive and trigger download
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

print("Done!")""",
    ]

    return make_notebook(cells, "MobileNetV2 Transfer Learning", "mobilenetv2")


def create_efficientnetb0_notebook():
    """Create the EfficientNetB0 notebook with proper escaping."""
    cells = [
        # Cell 1: GPU check
        """# Check GPU availability
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"GPU available: {gpus}")
else:
    print("⚠️  WARNING: No GPU detected! Training will be slow on CPU.")""",

        # Cell 2: Mount Drive
        """# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')""",

        # Cell 3: Clone repo
        """# Clone repository
import os
os.chdir('/content')
!git clone https://github.com/aadilchavhan/Aerial-Object-Classification-Detection
os.chdir('/content/Aerial-Object-Classification-Detection')
print(f"Working in: {os.getcwd()}")""",

        # Cell 4: Find and unzip dataset (same robust logic)
        """# Find and unzip classification_dataset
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

    # Robustly find or create classification_dataset with train/valid/test
    classif_dir = data_dir / "classification_dataset"
    if not classif_dir.exists():
        # Look for any folder containing train/valid/test
        for item in data_dir.iterdir():
            if item.is_dir():
                has_splits = all((item / split).exists() for split in ['train', 'valid', 'test'])
                if has_splits:
                    classif_dir = item
                    break
        # If still not found, create it by moving/symlinking
        if not classif_dir.exists():
            classif_dir = data_dir / "classification_dataset"
            classif_dir.mkdir(parents=True)
            # Move any split folders found into it
            for split in ['train', 'valid', 'test']:
                # Search in data_dir and subdirs
                for found in data_dir.rglob(split):
                    if found.is_dir() and found != classif_dir / split:
                        target = classif_dir / split
                        if target.exists():
                            shutil.rmtree(target)
                        shutil.move(str(found), str(target))
                        break

    # Verify splits exist and print counts
    for split in ['train', 'valid', 'test']:
        split_path = classif_dir / split
        if split_path.exists():
            classes = list(split_path.iterdir())
            print(f"  {split}: {[c.name for c in classes]}")
            for cls in classes:
                count = len(list(cls.glob('*')))
                print(f"    {cls.name}: {count}")
        else:
            print(f"  {split}: MISSING!")

    print(f"Dataset root: {data_dir}")
    print(f"Classification dir: {classif_dir}")""",

        # Cell 5: Set AERIAL_DATA and verify counts
        """# Set AERIAL_DATA and verify image counts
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

print(f"Expected: train=2662, valid=442, test=215")""",

        # Cell 6: Download EfficientNetB0 notop weights
        """# Download EfficientNetB0 notop weights (avoids 403 on Colab)
import urllib.request
import hashlib

weights_url = "https://storage.googleapis.com/keras-applications/efficientnetb0_notop.h5"
weights_path = "/content/efficientnetb0_notop.h5"
expected_size_range = (15_000_000, 18_000_000)  # 15-18 MB
expected_sha256 = "0683edcf6151811fb3ddd6f098ac48df644d74592c4919a5acdee1c37554add2"

print(f"Downloading from {weights_url}...")
urllib.request.urlretrieve(weights_url, weights_path)

# Verify file size
file_size = os.path.getsize(weights_path)
print(f"Downloaded size: {file_size:,} bytes ({file_size / 1024 / 1024:.2f} MB)")

if not (expected_size_range[0] <= file_size <= expected_size_range[1]):
    raise RuntimeError(f"File size {file_size} outside expected range {expected_size_range}")

# Verify SHA256
with open(weights_path, 'rb') as f:
    sha256 = hashlib.sha256(f.read()).hexdigest()
print(f"SHA256: {sha256}")

# Verify against expected hash
if sha256 != expected_sha256:
    raise RuntimeError(f"SHA256 mismatch! Expected {expected_sha256}, got {sha256}")
print("✅ SHA256 verified")

print(f"Weights saved to {weights_path}")""",

        # Cell 7: Build EfficientNetB0 model with explicit weights
        """# Build EfficientNetB0 model with explicit weights file
from src.models import build_efficientnetb0
model, base = build_efficientnetb0(weights_path="/content/efficientnetb0_notop.h5")
model.summary()""",

        # Cell 8: Verify ImageNet weights (stem_conv mean/std)
        """# Verify weights are ImageNet (not random init)
import numpy as np

# Find stem_conv layer (first Conv2D in EfficientNetB0)
stem_conv = None
for layer in base.layers:
    if layer.__class__.__name__ == 'Conv2D' and 'stem' in layer.name.lower():
        stem_conv = layer
        break

if stem_conv is None:
    # Fallback: first Conv2D layer
    for layer in base.layers:
        if layer.__class__.__name__ == 'Conv2D':
            stem_conv = layer
            break

if stem_conv is not None:
    kernel = stem_conv.get_weights()[0]
    mean_val = float(np.mean(kernel))
    std_val = float(np.std(kernel))
    print(f"stem_conv ({stem_conv.name}) kernel: mean={mean_val:.4f}, std={std_val:.4f}")
    # Random init would have std ~0.08; ImageNet weights have std > 0.3
    assert std_val > 0.3, f"std={std_val:.4f} too low - weights may be random init!"
    print("✅ ImageNet weights confirmed (std > 0.3)")
else:
    print("⚠️  Could not find stem_conv layer")""",

        # Cell 9: Train with transfer learning
        """# Train with transfer learning
from src.data_loader import get_datasets
from src.train import train_transfer

train_ds, valid_ds, test_ds = get_datasets()
print("Datasets ready")

history = train_transfer(model, base, name="efficientnetb0",
                         head_epochs=8, finetune_epochs=12,
                         train_ds=train_ds, valid_ds=valid_ds, test_ds=test_ds)""",

        # Cell 10: Print best epoch metrics
        """# Print best epoch metrics (VALID set only)
best_epoch = history['history']['val_loss'].index(min(history['history']['val_loss']))
print(f"Epochs run: {history['epochs_run']}")
print(f"Phase boundary: {history['phase_boundary_epoch']}")
print(f"Best epoch: {best_epoch + 1}")
print(f"Best val_loss: {history['history']['val_loss'][best_epoch]:.4f}")
print(f"Val accuracy at best: {history['history']['val_accuracy'][best_epoch]:.4f}")
print(f"Val recall at best: {history['history']['val_recall'][best_epoch]:.4f}")""",

        # Cell 11: Copy outputs
        """# Copy outputs to Google Drive and trigger download
import shutil
from pathlib import Path

output_dir = Path("/content/drive/MyDrive/aerial_outputs")
output_dir.mkdir(parents=True, exist_ok=True)

model_src = Path("/content/Aerial-Object-Classification-Detection/models/efficientnetb0_best.keras")
hist_src = Path("/content/Aerial-Object-Classification-Detection/reports/efficientnetb0_history.json")

if model_src.exists():
    shutil.copy2(model_src, output_dir / "efficientnetb0_best.keras")
    print(f"Copied model to {output_dir / 'efficientnetb0_best.keras'}")
else:
    print(f"Model not found at {model_src}")

if hist_src.exists():
    shutil.copy2(hist_src, output_dir / "efficientnetb0_history.json")
    print(f"Copied history to {output_dir / 'efficientnetb0_history.json'}")
else:
    print(f"History not found at {hist_src}")

# Trigger downloads
from google.colab import files
if model_src.exists():
    files.download(str(model_src))
if hist_src.exists():
    files.download(str(hist_src))

print("Done!")""",
    ]

    return make_notebook(cells, "EfficientNetB0 Transfer Learning", "efficientnetb0")


def validate_notebook(nb, path):
    """Validate notebook with nbformat and syntax check."""
    print(f"\n=== Validating {path.name} ===")

    # nbformat validation
    result = validate(nb)
    if result:
        print(f"  nbformat validation: FAILED - {result}")
        return False
    else:
        print(f"  nbformat validation: PASSED")

    # Syntax check for code cells
    all_ok = True
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == 'code':
            ok, msg = syntax_check_cell(cell.source, i + 1)
            status = "OK" if ok else "FAILED"
            print(f"  Cell {i+1}: {status} - {msg}")
            if not ok:
                all_ok = False
                # Print the problematic source for debugging
                print(f"    Source preview: {cell.source[:200]}...")

    return all_ok


def main():
    Path("C:/aerial-v2/notebooks").mkdir(parents=True, exist_ok=True)

    # Create and save custom CNN notebook
    nb_custom = create_custom_cnn_notebook()
    path_custom = Path("C:/aerial-v2/notebooks/04_custom_cnn.ipynb")
    with open(path_custom, 'w', encoding='utf-8') as f:
        nbf.write(nb_custom, f)
    print(f"Written: {path_custom} ({len(nb_custom.cells)} cells)")

    # Create and save MobileNetV2 notebook
    nb_mobilenet = create_mobilenetv2_notebook()
    path_mobilenet = Path("C:/aerial-v2/notebooks/05_mobilenetv2.ipynb")
    with open(path_mobilenet, 'w', encoding='utf-8') as f:
        nbf.write(nb_mobilenet, f)
    print(f"Written: {path_mobilenet} ({len(nb_mobilenet.cells)} cells)")

    # Create and save EfficientNetB0 notebook
    nb_efficientnet = create_efficientnetb0_notebook()
    path_efficientnet = Path("C:/aerial-v2/notebooks/06_efficientnetb0.ipynb")
    with open(path_efficientnet, 'w', encoding='utf-8') as f:
        nbf.write(nb_efficientnet, f)
    print(f"Written: {path_efficientnet} ({len(nb_efficientnet.cells)} cells)")

    # Validate all three
    ok1 = validate_notebook(nb_custom, path_custom)
    ok2 = validate_notebook(nb_mobilenet, path_mobilenet)
    ok3 = validate_notebook(nb_efficientnet, path_efficientnet)

    if ok1 and ok2 and ok3:
        print("\n✅ ALL NOTEBOOKS VALIDATED SUCCESSFULLY")
        return 0
    else:
        print("\n❌ VALIDATION FAILED")
        return 1


if __name__ == '__main__':
    exit(main())