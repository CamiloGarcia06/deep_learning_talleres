"""Preprocessing utilities for the Brain Tumor MRI project.

Reusable across all model notebooks (03, 04, 05). Encapsulates the design
decisions made in `proyecto_brain_tumor_preprocesamiento.ipynb`:

- Input size: 150x150
- Channels: 1 (grayscale)
- Resize: aspect-preserving with zero padding
- Per-image standardization (mean 0, std 1)
- Aspect-aware augmentation tuned for multi-sequence MRI (see notebook 02)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from tensorflow.keras import layers

IMG_SIZE = 150
CHANNELS = 1
AUTOTUNE = tf.data.AUTOTUNE

PROCESSED_DIR = Path('/app/data/processed')


def load_and_preprocess(path: tf.Tensor, label: tf.Tensor):
    """Read an image from disk and apply the disk-side preprocessing.

    Steps: decode → grayscale → resize_with_pad → cast float32 → scale to [0, 1].

    Per-image standardization is intentionally NOT applied here. It must run
    AFTER augmentation (brightness/contrast layers assume [0, 1] input). The
    model is responsible for the final standardization via `build_normalizer()`.
    """
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=CHANNELS, expand_animations=False)
    img = tf.image.resize_with_pad(img, IMG_SIZE, IMG_SIZE, method='bilinear')
    img = tf.cast(img, tf.float32) / 255.0
    img.set_shape((IMG_SIZE, IMG_SIZE, CHANNELS))
    return img, label


@keras.saving.register_keras_serializable(package='preprocessing')
class PerImageStandardization(tf.keras.layers.Layer):
    """Per-image standardization layer (mean 0, std 1 per image).

    Registered for serialization so models containing it can be saved/loaded
    with `model.save()` / `load_model()` without `custom_objects` plumbing.
    """

    def call(self, inputs):
        return tf.image.per_image_standardization(inputs)


def build_normalizer() -> tf.keras.layers.Layer:
    """Per-image standardization wrapped as a serializable Keras layer.

    Insert AFTER `build_augmentation()` and BEFORE the first Conv2D. Active
    in both training and inference (unlike augmentation which is train-only).
    """
    return PerImageStandardization(name='per_image_standardization')


def build_dataset(paths, labels, batch_size: int = 32, shuffle: bool = False,
                  cache: bool = True, seed: int = 42) -> tf.data.Dataset:
    """Wrap a list of (path, label) pairs into an optimized tf.data pipeline."""
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 2048), seed=seed,
                        reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds


def build_augmentation() -> tf.keras.Sequential:
    """Augmentation layer block. Plug it as the first layer of the model.

    Tuned for this dataset's natural variability (multiple anatomical
    planes and MRI sequences) — see notebook 02 for the rationale.
    """
    return tf.keras.Sequential([
        layers.RandomFlip('horizontal'),       # L/R brain symmetry holds
        layers.RandomRotation(0.025),          # ±9° — small, dataset already has varied orientations
        layers.RandomZoom(0.10),               # ±10% — brain occupies frame at varying scales
        layers.RandomTranslation(0.05, 0.05),  # ±5% — brain not always centered
        layers.RandomBrightness(0.08, value_range=(0.0, 1.0)),  # softer than 0.15 to avoid BN drift
        layers.RandomContrast(0.08),
    ], name='data_augmentation')


def load_split_artifacts():
    """Return (splits_df, class_mapping, class_weight) saved by notebook 02."""
    splits = pd.read_csv(PROCESSED_DIR / 'splits.csv')
    with open(PROCESSED_DIR / 'class_mapping.json') as f:
        class_mapping = json.load(f)
    with open(PROCESSED_DIR / 'class_weight.json') as f:
        class_weight = {int(k): float(v) for k, v in json.load(f).items()}
    return splits, class_mapping, class_weight


def make_datasets(batch_size: int = 32, seed: int = 42):
    """Convenience: load splits.csv and return (train_ds, val_ds, test_ds, class_weight)."""
    splits, class_mapping, class_weight = load_split_artifacts()
    out = {}
    for split in ['train', 'val', 'test']:
        sub = splits[splits['split'] == split]
        out[split] = build_dataset(
            sub['path'].tolist(), sub['label'].astype(int).tolist(),
            batch_size=batch_size, shuffle=(split == 'train'), seed=seed,
        )
    return out['train'], out['val'], out['test'], class_weight, class_mapping
