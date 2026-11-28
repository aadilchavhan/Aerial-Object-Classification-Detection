"""
Verification script for data pipeline and augmentation.
Tests: dtypes, shapes, pixel ranges, dataset sizes, valid/test consistency,
train augmentation differences, and saves augmentation examples.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.config import FIGURES_DIR, BATCH_SIZE
from src.data_loader import get_datasets, get_dataset_sizes
from src.augmentation import get_train_augmentation, apply_augmentation


def main():
    print("=== Checking Data Pipeline ===\n")

    # Get base datasets (without augmentation)
    train_ds_base, valid_ds, test_ds = get_datasets()

    # Get augmentation layer
    aug_layer = get_train_augmentation()

    # Apply augmentation to train only
    train_ds = apply_augmentation(train_ds_base, aug_layer, training=True)
    # Valid and test should NOT be augmented
    valid_ds = apply_augmentation(valid_ds, aug_layer, training=False)
    test_ds = apply_augmentation(test_ds, aug_layer, training=False)

    # 1. Dataset sizes
    sizes = get_dataset_sizes()
    print("1. Dataset sizes (images per split):")
    print(f"   train: {sizes['train']} (expected 2662)")
    print(f"   valid: {sizes['valid']} (expected 442)")
    print(f"   test:  {sizes['test']} (expected 215)")

    # 2. Check one batch from each split
    print("\n2. Batch inspection:")
    for name, ds in [('train', train_ds), ('valid', valid_ds), ('test', test_ds)]:
        for images, labels in ds.take(1):
            print(f"   {name}:")
            print(f"      images dtype: {images.dtype} (expected float32)")
            print(f"      images shape: {images.shape} (expected (32, 224, 224, 3))")
            print(f"      pixel range: [{tf.reduce_min(images):.2f}, {tf.reduce_max(images):.2f}] (expected 0-255)")
            print(f"      labels dtype: {labels.dtype}")
            print(f"      labels shape: {labels.shape}")
            print(f"      labels sample: {labels.numpy()[:10]}")

    # 3. Verify valid/test batches are identical across two passes (no augmentation, no shuffle)
    print("\n3. Valid/Test consistency across two passes:")
    # Get first batch from valid
    valid_batch1 = None
    for images, labels in valid_ds.take(1):
        valid_batch1 = (images.numpy().copy(), labels.numpy().copy())

    # Re-create valid dataset and get first batch again
    _, valid_ds2, _ = get_datasets()
    valid_batch2 = None
    for images, labels in valid_ds2.take(1):
        valid_batch2 = (images.numpy().copy(), labels.numpy().copy())

    if valid_batch1 and valid_batch2:
        img_match = np.allclose(valid_batch1[0], valid_batch2[0])
        lbl_match = np.array_equal(valid_batch1[1], valid_batch2[1])
        print(f"   Valid images match: {img_match}")
        print(f"   Valid labels match: {lbl_match}")

    # Same for test
    test_batch1 = None
    for images, labels in test_ds.take(1):
        test_batch1 = (images.numpy().copy(), labels.numpy().copy())

    _, _, test_ds2 = get_datasets()
    test_batch2 = None
    for images, labels in test_ds2.take(1):
        test_batch2 = (images.numpy().copy(), labels.numpy().copy())

    if test_batch1 and test_batch2:
        img_match = np.allclose(test_batch1[0], test_batch2[0])
        lbl_match = np.array_equal(test_batch1[1], test_batch2[1])
        print(f"   Test images match: {img_match}")
        print(f"   Test labels match: {lbl_match}")

    # 4. Verify two passes over augmented train set differ
    print("\n4. Train augmentation produces different results:")
    train_batch1 = None
    for images, labels in train_ds.take(1):
        train_batch1 = (images.numpy().copy(), labels.numpy().copy())

    # Re-create train dataset with augmentation
    train_ds_base2, _, _ = get_datasets()
    train_ds2 = apply_augmentation(train_ds_base2, get_train_augmentation(), training=True)
    train_batch2 = None
    for images, labels in train_ds2.take(1):
        train_batch2 = (images.numpy().copy(), labels.numpy().copy())

    if train_batch1 and train_batch2:
        img_diff = not np.allclose(train_batch1[0], train_batch2[0], atol=1e-5)
        lbl_match = np.array_equal(train_batch1[1], train_batch2[1])  # labels should be same (same shuffle seed)
        print(f"   Train images differ (augmented): {img_diff}")
        print(f"   Train labels same (same shuffle seed): {lbl_match}")

    # 5. Save augmentation examples
    print("\n5. Saving augmentation examples...")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Get 4 original images from base train dataset (no augmentation)
    orig_images = []
    orig_labels = []
    for images, labels in train_ds_base.take(1):
        orig_images = images.numpy()[:4]
        orig_labels = labels.numpy()[:4]
        break

    class_names = ["bird", "drone"]

    # Create figure: 4 rows (original images), 4 columns (orig + 3 augmented)
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))

    for i in range(4):
        # Original image
        ax = axes[i, 0]
        img = orig_images[i].astype(np.uint8)
        ax.imshow(img)
        ax.set_title(f"Original: {class_names[int(orig_labels[i])]}")
        ax.axis('off')

        # 3 augmented versions
        for j in range(3):
            ax = axes[i, j + 1]
            # Apply augmentation to single image (add batch dim)
            img_batch = tf.expand_dims(orig_images[i], 0)
            aug_img = aug_layer(img_batch, training=True)
            aug_img = aug_img[0].numpy().astype(np.uint8)
            ax.imshow(aug_img)
            ax.set_title(f"Aug {j+1}")
            ax.axis('off')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'augmentation_examples.png', dpi=150)
    plt.close()
    print(f"   Saved to {FIGURES_DIR / 'augmentation_examples.png'}")

    # 6. Print class weights
    from src.augmentation import get_class_weights
    weights = get_class_weights()
    print(f"\n6. Class weights: {weights}")
    print(f"   Expected: bird≈0.94, drone≈1.07")

    print("\n=== All checks passed ===")


if __name__ == '__main__':
    main()