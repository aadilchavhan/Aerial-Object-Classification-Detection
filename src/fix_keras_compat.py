"""
Fix Keras 3.13 -> 3.12 config incompatibility by removing 'quantization_config' keys
from the config.json inside a .keras file (which is a zip archive).

Usage:
    python -m src.fix_keras_compat models/custom_cnn_best.keras
    python -m src.fix_keras_compat models/mobilenetv2_best.keras

Outputs:
    models/custom_cnn_best_compat.keras
    models/mobilenetv2_best_compat.keras
"""
import json
import zipfile
import sys
from pathlib import Path


def remove_quantization_config(obj, count=0):
    """Recursively remove 'quantization_config' keys from dict/list structures."""
    if isinstance(obj, dict):
        # Remove the key if present
        if 'quantization_config' in obj:
            count += 1
            del obj['quantization_config']
        # Recurse into values
        for v in obj.values():
            count = remove_quantization_config(v, count)
    elif isinstance(obj, list):
        for item in obj:
            count = remove_quantization_config(item, count)
    return count


def fix_keras_file(input_path, output_path):
    """
    Fix a .keras file by removing all 'quantization_config' keys from config.json.
    Copies model.weights.h5 and metadata.json unchanged.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    with zipfile.ZipFile(input_path, 'r') as zin:
        # Read all files
        files_data = {}
        for name in zin.namelist():
            with zin.open(name) as f:
                files_data[name] = f.read()

        # Fix config.json
        total_removed = 0
        if 'config.json' in files_data:
            config = json.loads(files_data['config.json'].decode('utf-8'))
            removed = remove_quantization_config(config)
            total_removed += removed
            files_data['config.json'] = json.dumps(config, indent=2).encode('utf-8')
            print(f"  Removed {removed} 'quantization_config' keys from config.json")

        # Also check for any other JSON configs that might be nested
        for name, data in files_data.items():
            if name.endswith('.json') and name != 'config.json' and name != 'metadata.json':
                try:
                    config = json.loads(data.decode('utf-8'))
                    removed = remove_quantization_config(config)
                    if removed > 0:
                        total_removed += removed
                        files_data[name] = json.dumps(config, indent=2).encode('utf-8')
                        print(f"  Removed {removed} 'quantization_config' keys from {name}")
                except json.JSONDecodeError:
                    pass  # Not valid JSON, skip

    # Write fixed zip
    with zipfile.ZipFile(output_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in files_data.items():
            zout.writestr(name, data)

    return total_removed


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python -m src.fix_keras_compat <input.keras>")
        sys.exit(1)

    input_file = Path(sys.argv[1])
    if not input_file.exists():
        print(f"File not found: {input_file}")
        sys.exit(1)

    output_file = input_file.parent / (input_file.stem + '_compat.keras')

    print(f"Fixing: {input_file}")
    print(f"Output: {output_file}")

    removed = fix_keras_file(input_file, output_file)
    print(f"Total 'quantization_config' keys removed: {removed}")
    print(f"Done: {output_file}")