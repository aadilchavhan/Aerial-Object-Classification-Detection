"""
Create YOLOv8 detection notebook (07_yolov8_detection.ipynb) using nbformat.
Uses proper escaping for newlines in f-strings and validates syntax.
"""
import nbformat as nbf
from nbformat.validator import validate
from pathlib import Path


def make_notebook(cells, title, name):
    """Create a notebook from cell sources."""
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell(f"## Colab Setup for {title}"))

    for cell_source in cells:
        nb.cells.append(nbf.v4.new_code_cell(cell_source))

    return nb


def syntax_check_cell(source, cell_num):
    """Check if Python code compiles. Skip Colab magic (!, %)."""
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


def create_yolov8_notebook():
    """Create the YOLOv8 detection notebook with proper escaping."""
    cells = []

    # Cell 1: GPU check
    cells.append(
        "# Check GPU availability\n"
        "import torch\n"
        "import subprocess\n\n"
        "print(f\"torch version: {torch.__version__}\")\n"
        "print(f\"CUDA available: {torch.cuda.is_available()}\")\n\n"
        "if torch.cuda.is_available():\n"
        "    print(f\"GPU: {torch.cuda.get_device_name(0)}\")\n"
        "    print(f\"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\")\n"
        "else:\n"
        "    print(\"WARNING: No GPU detected! Training will be slow on CPU.\")\n\n"
        "# Also run nvidia-smi\n"
        "try:\n"
        "    result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)\n"
        "    print(result.stdout)\n"
        "except Exception as e:\n"
        "    print(f\"nvidia-smi failed: {e}\")"
    )

    # Cell 2: Mount Drive
    cells.append(
        "# Mount Google Drive\n"
        "from google.colab import drive\n"
        "drive.mount('/content/drive')"
    )

    # Cell 3: Clone repo
    cells.append(
        "# Clone repository\n"
        "import os\n"
        "os.chdir('/content')\n"
        "!git clone https://github.com/aadilchavhan/Aerial-Object-Classification-Detection\n"
        "os.chdir('/content/Aerial-Object-Classification-Detection')\n"
        "print(f\"Working in: {os.getcwd()}\")"
    )

    # Cell 4: Install ultralytics
    cells.append(
        "# Install ultralytics pinned to laptop version\n"
        "import subprocess\n"
        "import sys\n\n"
        "ultralytics_version = \"8.4.220\"\n"
        "print(f\"Installing ultralytics=={ultralytics_version}...\")\n"
        "subprocess.check_call([sys.executable, '-m', 'pip', 'install', f'ultralytics=={ultralytics_version}'])\n"
        "print(\"Install complete\")"
    )

    # Cell 5: Find and unzip object_detection dataset
    cells.append(
        "# Find and unzip object_detection_Dataset\n"
        "import glob\n"
        "import zipfile\n"
        "import shutil\n"
        "from pathlib import Path\n\n"
        "# Search recursively for object_detection zip\n"
        "zip_pattern = \"/content/drive/MyDrive/**/*object_detection*.zip\"\n"
        "zip_files = glob.glob(zip_pattern, recursive=True)\n\n"
        "if not zip_files:\n"
        "    print(\"ERROR: No object_detection zip found in Google Drive!\")\n"
        "else:\n"
        "    zip_path = zip_files[0]\n"
        "    print(f\"Found zip: {zip_path}\")\n\n"
        "    data_dir = Path(\"/content/data\")\n"
        "    if data_dir.exists():\n"
        "        shutil.rmtree(data_dir)\n"
        "    data_dir.mkdir(parents=True)\n\n"
        "    with zipfile.ZipFile(zip_path, 'r') as zf:\n"
        "        zf.extractall(data_dir)\n\n"
        "    det_dir = None\n"
        "    for item in data_dir.rglob('*'):\n"
        "        if item.is_dir():\n"
        "            has_splits = True\n"
        "            for split in ['train', 'valid', 'test']:\n"
        "                if not (item / split / 'images').exists() or not (item / split / 'labels').exists():\n"
        "                    has_splits = False\n"
        "                    break\n"
        "            if has_splits:\n"
        "                det_dir = item\n"
        "                break\n\n"
        "    if det_dir is None:\n"
        "        print(\"ERROR: Could not find train/valid/test structure!\")\n"
        "    else:\n"
        "        print(f\"Detection dataset root: {det_dir}\")\n"
        "        for split in ['train', 'valid', 'test']:\n"
        "            img_dir = det_dir / split / 'images'\n"
        "            lbl_dir = det_dir / split / 'labels'\n"
        "            n_img = len(list(img_dir.glob('*'))) if img_dir.exists() else 0\n"
        "            n_lbl = len(list(lbl_dir.glob('*'))) if lbl_dir.exists() else 0\n"
        "            print(f\"  {split}: {n_img} images, {n_lbl} labels\")\n\n"
        "        expected = {'train': 2728, 'valid': 448, 'test': 224}\n"
        "        actual = {}\n"
        "        for split in ['train', 'valid', 'test']:\n"
        "            img_dir = det_dir / split / 'images'\n"
        "            actual[split] = len(list(img_dir.glob('*'))) if img_dir.exists() else 0\n"
        "        print(f\"Expected: {expected}\")\n"
        "        print(f\"Actual:   {actual}\")\n"
        "        if actual == expected:\n"
        "            print(\"Counts match laptop!\")\n"
        "        else:\n"
        "            print(\"Counts DO NOT match laptop!\")"
    )

    # Cell 6: Write data.yaml at runtime
    cells.append(
        "# Write data.yaml at runtime with absolute paths\n"
        "from pathlib import Path\n\n"
        "data_dir = Path(\"/content/data\")\n"
        "det_dir = None\n"
        "for item in data_dir.rglob('*'):\n"
        "    if item.is_dir():\n"
        "        has_splits = True\n"
        "        for split in ['train', 'valid', 'test']:\n"
        "            if not (item / split / 'images').exists() or not (item / split / 'labels').exists():\n"
        "                has_splits = False\n"
        "                break\n"
        "        if has_splits:\n"
        "            det_dir = item\n"
        "            break\n\n"
        "if det_dir is None:\n"
        "    raise RuntimeError(\"Detection dataset not found!\")\n\n"
        "class_names = ['Bird', 'drone']\n\n"
        "yaml_content = f\"\"\"path: {det_dir}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "nc: 2\n"
        "names: {class_names}\n"
        "\"\"\"\n\n"
        "yaml_path = Path(\"/content/data.yaml\")\n"
        "yaml_path.write_text(yaml_content)\n"
        "print(f\"Written data.yaml to {yaml_path}\")\n"
        "print(yaml_content)"
    )

    # Cell 7: Train YOLOv8n (with resume support)
    cells.append(
        "# Train YOLOv8n with resume support\n"
        "from ultralytics import YOLO\n"
        "from pathlib import Path\n\n"
        "project_dir = Path(\"/content/drive/MyDrive/aerial_outputs/yolo_runs\")\n"
        "project_dir.mkdir(parents=True, exist_ok=True)\n"
        "run_dir = project_dir / \"yolov8n_bird_drone\"\n"
        "last_pt = run_dir / \"weights\" / \"last.pt\"\n\n"
        "if last_pt.exists():\n"
        "    print(f\"Resuming from: {last_pt}\")\n"
        "    model = YOLO(str(last_pt))\n"
        "    results = model.train(resume=True)\n"
        "else:\n"
        "    print(\"Starting fresh training from yolov8n.pt\")\n"
        "    model = YOLO(\"yolov8n.pt\")\n"
        "    results = model.train(\n"
        "        data=\"/content/data.yaml\",\n"
        "        epochs=50,\n"
        "        imgsz=640,\n"
        "        batch=16,\n"
        "        patience=15,\n"
        "        seed=42,\n"
        "        project=str(project_dir),\n"
        "        name=\"yolov8n_bird_drone\",\n"
        "        exist_ok=True,\n"
        "        plots=True,\n"
        "        workers=2\n"
        "    )\n\n"
        "print(\"Training complete!\")\n"
        "print(f\"Best model saved to: {run_dir}/weights/best.pt\")"
    )

    # Cell 8: Validate on VALID and TEST splits
    cells.append(
        "# Validate on VALID and TEST splits\n"
        "from ultralytics import YOLO\n"
        "import json\n\n"
        "run_dir = Path(\"/content/drive/MyDrive/aerial_outputs/yolo_runs\") / \"yolov8n_bird_drone\"\n"
        "best_path = run_dir / \"weights\" / \"best.pt\"\n"
        "model = YOLO(str(best_path))\n\n"
        "print(\"=== VALIDATION SET ===\")\n"
        "val_metrics = model.val(data=\"/content/data.yaml\", split=\"val\")\n"
        "print(f\"Precision: {val_metrics.box.mp:.4f}\")\n"
        "print(f\"Recall:    {val_metrics.box.mr:.4f}\")\n"
        "print(f\"mAP50:     {val_metrics.box.map50:.4f}\")\n"
        "print(f\"mAP50-95:  {val_metrics.box.map:.4f}\")\n\n"
        "print(\"\\n=== TEST SET ===\")\n"
        "test_metrics = model.val(data=\"/content/data.yaml\", split=\"test\")\n"
        "print(f\"Precision: {test_metrics.box.mp:.4f}\")\n"
        "print(f\"Recall:    {test_metrics.box.mr:.4f}\")\n"
        "print(f\"mAP50:     {test_metrics.box.map50:.4f}\")\n"
        "print(f\"mAP50-95:  {test_metrics.box.map:.4f}\")\n\n"
        "print(f\"\\nSpeed (ms/image): {val_metrics.speed['inference']:.2f}\")\n\n"
        "metrics_dict = {\n"
        "    'valid': {\n"
        "        'precision': float(val_metrics.box.mp),\n"
        "        'recall': float(val_metrics.box.mr),\n"
        "        'mAP50': float(val_metrics.box.map50),\n"
        "        'mAP50-95': float(val_metrics.box.map),\n"
        "        'speed_ms_per_image': float(val_metrics.speed['inference'])\n"
        "    },\n"
        "    'test': {\n"
        "        'precision': float(test_metrics.box.mp),\n"
        "        'recall': float(test_metrics.box.mr),\n"
        "        'mAP50': float(test_metrics.box.map50),\n"
        "        'mAP50-95': float(test_metrics.box.map),\n"
        "        'speed_ms_per_image': float(test_metrics.speed['inference'])\n"
        "    }\n"
        "}\n\n"
        "with open(\"/content/yolo_metrics.json\", 'w') as f:\n"
        "    json.dump(metrics_dict, f, indent=2)\n"
        "print(\"\\nSaved metrics to /content/yolo_metrics.json\")"
    )

    # Cell 9: Predict on 8 random TEST images
    cells.append(
        "# Predict on 8 random TEST images\n"
        "from ultralytics import YOLO\n"
        "from pathlib import Path\n"
        "import random\n\n"
        "run_dir = Path(\"/content/drive/MyDrive/aerial_outputs/yolo_runs\") / \"yolov8n_bird_drone\"\n"
        "best_path = run_dir / \"weights\" / \"best.pt\"\n"
        "model = YOLO(str(best_path))\n\n"
        "test_img_dir = Path(\"/content/data\")\n"
        "for item in test_img_dir.rglob('test/images'):\n"
        "    if item.is_dir():\n"
        "        test_img_dir = item\n"
        "        break\n\n"
        "test_images = list(test_img_dir.glob('*'))\n"
        "selected = random.sample(test_images, min(8, len(test_images)))\n\n"
        "output_dir = Path(\"/content/annotated_test\")\n"
        "output_dir.mkdir(parents=True, exist_ok=True)\n\n"
        "for img_path in selected:\n"
        "    model.predict(source=str(img_path), conf=0.25, save=True, project=str(output_dir), name=\"preds\", exist_ok=True)\n\n"
        "print(f\"Annotated images saved to {output_dir}/preds/\")"
    )

    # Cell 10: Copy outputs and trigger download
    cells.append(
        "# Copy outputs to Google Drive and trigger download\n"
        "import shutil\n"
        "from pathlib import Path\n\n"
        "run_dir = Path(\"/content/drive/MyDrive/aerial_outputs/yolo_runs\") / \"yolov8n_bird_drone\"\n"
        "output_dir = Path(\"/content/drive/MyDrive/aerial_outputs/yolo\")\n"
        "output_dir.mkdir(parents=True, exist_ok=True)\n\n"
        "files_to_copy = [\n"
        "    (run_dir / \"weights\" / \"best.pt\", \"best.pt\"),\n"
        "    (run_dir / \"results.csv\", \"results.csv\"),\n"
        "    (run_dir / \"results.png\", \"results.png\"),\n"
        "    (run_dir / \"confusion_matrix.png\", \"confusion_matrix.png\"),\n"
        "    (run_dir / \"PR_curve.png\", \"PR_curve.png\"),\n"
        "    (Path(\"/content/yolo_metrics.json\"), \"yolo_metrics.json\"),\n"
        "]\n\n"
        "for src, dst_name in files_to_copy:\n"
        "    src_path = Path(src)\n"
        "    if src_path.exists():\n"
        "        shutil.copy2(src_path, output_dir / dst_name)\n"
        "        print(f\"Copied {dst_name}\")\n"
        "    else:\n"
        "        print(f\"NOT FOUND: {src}\")\n\n"
        "annotated_dir = Path(\"/content/annotated_test/preds\")\n"
        "if annotated_dir.exists():\n"
        "    for img in annotated_dir.glob('*'):\n"
        "        shutil.copy2(img, output_dir / img.name)\n"
        "    print(\"Copied annotated images\")\n"
        "else:\n"
        "    print(\"Annotated images not found\")\n\n"
        "print(f\"\\nAll outputs copied to: {output_dir}\")\n\n"
        "from google.colab import files\n"
        "files.download(str(output_dir / \"best.pt\"))\n"
        "files.download(str(output_dir / \"results.csv\"))\n"
        "files.download(str(output_dir / \"yolo_metrics.json\"))\n\n"
        "print(\"\\nDone!\")"
    )

    return make_notebook(cells, "YOLOv8 Detection Training", "yolov8_detection")


def validate_notebook(nb, path):
    """Validate notebook with nbformat and syntax check."""
    print(f"\n=== Validating {path.name} ===")

    result = validate(nb)
    if result:
        print(f"  nbformat validation: FAILED - {result}")
        return False
    else:
        print(f"  nbformat validation: PASSED")

    all_ok = True
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == 'code':
            lines = cell.source.split('\n')
            filtered_lines = [l for l in lines if not l.strip().startswith(('!', '%'))]
            filtered_source = '\n'.join(filtered_lines)
            if filtered_source.strip():
                try:
                    compile(filtered_source, f"cell_{i+1}", "exec")
                    print(f"  Cell {i+1}: cell {i+1} OK")
                except SyntaxError as e:
                    print(f"  Cell {i+1}: FAILED - {e.msg} at line {e.lineno}")
                    all_ok = False

    return all_ok


def main():
    Path("C:/aerial-v2/notebooks").mkdir(parents=True, exist_ok=True)

    nb = create_yolov8_notebook()
    path = Path("C:/aerial-v2/notebooks/07_yolov8_detection.ipynb")
    with open(path, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Written: {path} ({len(nb.cells)} cells)")

    ok = validate_notebook(nb, path)

    if ok:
        print("\nNOTEBOOK VALIDATED SUCCESSFULLY")
        return 0
    else:
        print("\nVALIDATION FAILED")
        return 1


if __name__ == '__main__':
    exit(main())