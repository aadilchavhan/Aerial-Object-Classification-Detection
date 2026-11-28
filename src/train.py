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


def train_transfer(model, base, name, head_epochs, finetune_epochs, train_ds, valid_ds, test_ds=None):
    """
    Two-phase transfer learning training:
    Phase 1: Freeze base, train head only (head_epochs)
    Phase 2: Unfreeze top 30 layers (except BN), fine-tune with low LR (finetune_epochs)

    Args:
        model: Full model (from build_mobilenetv2)
        base: Base MobileNetV2 model
        name: String name for saving
        head_epochs: Epochs for phase 1
        finetune_epochs: Epochs for phase 2
        train_ds: Training dataset (unaugmented)
        valid_ds: Validation dataset
        test_ds: Test dataset (NOT used in training)

    Returns:
        dict: Merged history and metadata
    """
    from src.models import unfreeze_top_layers

    # Set random seed
    keras.utils.set_random_seed(SEED)

    # Get class weights
    class_weights = get_class_weights()

    # Get augmentation layer
    aug_layer = get_train_augmentation()

    def augment_batch(images, labels):
        augmented = aug_layer(images, training=True)
        return augmented, labels

    train_ds_aug = train_ds.map(augment_batch, num_parallel_calls=tf.data.AUTOTUNE)

    # Phase 1: Train head only (base frozen)
    print(f"\n=== Phase 1: Training head for {head_epochs} epochs ===")
    base.trainable = False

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

    callbacks_phase1 = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f'{name}_best.keras'),
            monitor='val_loss', save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', patience=3, factor=0.2, min_lr=1e-7, verbose=1
        ),
    ]

    start_time = time.time()
    history1 = model.fit(
        train_ds_aug,
        validation_data=valid_ds,
        epochs=head_epochs,
        class_weight=class_weights,
        callbacks=callbacks_phase1,
        verbose=1
    )
    time_phase1 = time.time() - start_time

    # Get best val_loss from phase 1
    best_val_loss_phase1 = min(history1.history['val_loss'])

    # Phase 2: Fine-tune top layers
    print(f"\n=== Phase 2: Fine-tuning for {finetune_epochs} epochs ===")
    unfrozen_count = unfreeze_top_layers(model, base, n=30)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc')
        ]
    )

    # ModelCheckpoint with initial_value_threshold to keep best across both phases
    callbacks_phase2 = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODELS_DIR / f'{name}_best.keras'),
            monitor='val_loss', save_best_only=True,
            initial_value_threshold=best_val_loss_phase1,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', patience=3, factor=0.2, min_lr=1e-7, verbose=1
        ),
    ]

    start_time2 = time.time()
    history2 = model.fit(
        train_ds_aug,
        validation_data=valid_ds,
        epochs=finetune_epochs,
        class_weight=class_weights,
        callbacks=callbacks_phase2,
        verbose=1
    )
    time_phase2 = time.time() - start_time2

    # Merge histories
    merged_history = {}
    for key in history1.history:
        merged_history[key] = history1.history[key] + history2.history.get(key, [])

    total_epochs = len(merged_history['loss'])
    phase_boundary = len(history1.history['loss'])
    total_time = time_phase1 + time_phase2

    # Count trainable params in phase 2
    trainable_params_phase2 = sum(p.numpy().size for p in model.trainable_variables)

    # Save merged history
    history_dict = {k: [float(v) for v in vals] for k, vals in merged_history.items()}
    metadata = {
        'history': history_dict,
        'epochs_run': total_epochs,
        'phase_boundary_epoch': phase_boundary,
        'training_time_seconds': round(total_time, 2),
        'total_params': model.count_params(),
        'trainable_params_phase2': int(trainable_params_phase2)
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / f'{name}_history.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # Plot curves with vertical line at phase boundary
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax in axes:
        ax.axvline(x=phase_boundary - 0.5, color='red', linestyle='--', alpha=0.5, label='Fine-tune start')

    # Accuracy
    axes[0].plot(merged_history['accuracy'], label='train')
    axes[0].plot(merged_history['val_accuracy'], label='valid')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(merged_history['loss'], label='train')
    axes[1].plot(merged_history['val_loss'], label='valid')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'{name}_curves.png', dpi=150)
    plt.close()

    print(f"\nTransfer training completed in {total_time:.1f}s ({total_epochs} epochs)")
    print(f"  Phase 1: {phase_boundary} epochs, {time_phase1:.1f}s")
    print(f"  Phase 2: {total_epochs - phase_boundary} epochs, {time_phase2:.1f}s")
    print(f"  Unfrozen layers: {unfrozen_count}")
    print(f"  Trainable params in phase 2: {trainable_params_phase2:,}")
    print(f"  Best val_loss: {min(merged_history['val_loss']):.4f}")
    print(f"  Saved model to {MODELS_DIR / f'{name}_best.keras'}")
    print(f"  Saved history to {REPORTS_DIR / f'{name}_history.json'}")
    print(f"  Saved curves to {FIGURES_DIR / f'{name}_curves.png'}")

    return metadata


if __name__ == '__main__':
    # Quick test with dummy data
    from src.models import build_custom_cnn
    from src.data_loader import get_datasets

    train_ds, valid_ds, test_ds = get_datasets()
    model = build_custom_cnn()
    print("Train module ready")