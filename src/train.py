"""
Training utilities for Aerial Object Classification models.
"""
import os
import json
import time
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from src.config import SEED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR
from src.augmentation import get_train_augmentation, get_class_weights


def train_model(model, name, epochs, train_ds, valid_ds, test_ds=None):
    """
    Train a model with standard settings.

    Args:
        model: Keras model to train
        name: String name for saving (e.g., "custom_cnn")
        epochs: Maximum epochs
        train_ds: Training tf.data.Dataset (unaugmented)
        valid_ds: Validation tf.data.Dataset
        test_ds: Test tf.data.Dataset (NOT used in training, only for final eval)

    Returns:
        dict: Training history and metadata
    """
    # Set random seed for reproducibility
    keras.utils.set_random_seed(SEED)

    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc')
        ]
    )

    # Get class weights
    class_weights = get_class_weights()

    # Get augmentation layer
    aug_layer = get_train_augmentation()

    # Apply augmentation to train dataset only (via map)
    def augment_batch(images, labels):
        augmented = aug_layer(images, training=True)
        return augmented, labels

    train_ds_aug = train_ds.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f'{name}_best.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            patience=4,
            factor=0.2,
            min_lr=1e-7,
            verbose=1
        ),
    ]

    # Train
    start_time = time.time()
    history = model.fit(
        train_ds_aug,
        validation_data=valid_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    training_time = time.time() - start_time

    # Get epochs actually run
    epochs_run = len(history.history['loss'])

    # Save history and metadata
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    metadata = {
        'history': history_dict,
        'epochs_run': epochs_run,
        'training_time_seconds': round(training_time, 2),
        'total_params': model.count_params()
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / f'{name}_history.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # Plot curves
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='train')
    axes[0].plot(history.history['val_accuracy'], label='valid')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history.history['loss'], label='train')
    axes[1].plot(history.history['val_loss'], label='valid')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'{name}_curves.png', dpi=150)
    plt.close()

    print(f"\nTraining completed in {training_time:.1f}s ({epochs_run} epochs)")
    print(f"Best val_loss: {min(history.history['val_loss']):.4f}")
    print(f"Saved model to {MODELS_DIR / f'{name}_best.keras'}")
    print(f"Saved history to {REPORTS_DIR / f'{name}_history.json'}")
    print(f"Saved curves to {FIGURES_DIR / f'{name}_curves.png'}")

    return metadata


if __name__ == '__main__':
    # Quick test with dummy data
    from src.models import build_custom_cnn
    from src.data_loader import get_datasets

    train_ds, valid_ds, test_ds = get_datasets()
    model = build_custom_cnn()
    print("Train module ready")