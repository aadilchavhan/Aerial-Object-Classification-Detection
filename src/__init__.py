"""
Aerial Object Classification & Detection - src package.
"""
from .config import (
    PROJECT_ROOT, DATA_ROOT, CLASSIFICATION_DATA_DIR, DETECTION_DATA_DIR,
    MODELS_DIR, REPORTS_DIR, FIGURES_DIR, LOGS_DIR, APP_DIR, NOTEBOOKS_DIR,
    IMG_SIZE, BATCH_SIZE, SEED, CLASS_NAMES, NUM_CLASSES
)
from .models import build_custom_cnn, build_mobilenetv2, build_efficientnetb0, unfreeze_top_layers
from .data_loader import get_datasets, get_dataset_sizes
from .augmentation import get_train_augmentation, get_class_weights
from .train import train_model, train_transfer
from .evaluate import evaluate_model_on_dataset, run_evaluation, measure_inference_time

__all__ = [
    # config
    'PROJECT_ROOT', 'DATA_ROOT', 'CLASSIFICATION_DATA_DIR', 'DETECTION_DATA_DIR',
    'MODELS_DIR', 'REPORTS_DIR', 'FIGURES_DIR', 'LOGS_DIR', 'APP_DIR', 'NOTEBOOKS_DIR',
    'IMG_SIZE', 'BATCH_SIZE', 'SEED', 'CLASS_NAMES', 'NUM_CLASSES',
    # models
    'build_custom_cnn', 'build_mobilenetv2', 'build_efficientnetb0', 'unfreeze_top_layers',
    # data_loader
    'get_datasets', 'get_dataset_sizes',
    # augmentation
    'get_train_augmentation', 'get_class_weights',
    # train
    'train_model', 'train_transfer',
    # evaluate
    'evaluate_model_on_dataset', 'run_evaluation', 'measure_inference_time',
]