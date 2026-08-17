"""Train an EfficientNet-B0 dog/cat classifier on the official images."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras


RANDOM_STATE = 42
IMAGE_SIZE = (200, 200)
BATCH_SIZE = 32


def label_from_filename(path: Path) -> int:
    prefix = path.name.split(".", 1)[0].lower()
    if prefix == "cat":
        return 0
    if prefix == "dog":
        return 1
    raise ValueError(f"Cannot infer cat/dog label from {path.name}.")


def discover_images(directory: Path) -> tuple[list[Path], list[int]]:
    paths = sorted(directory.glob("*.jpg"))
    labels = [label_from_filename(path) for path in paths]
    if not paths or set(labels) != {0, 1}:
        raise ValueError("Training directory must contain both cat.*.jpg and dog.*.jpg files.")
    return paths, labels


def stratified_split(
    paths: Sequence[Path], labels: Sequence[int], max_images: int | None = None
) -> tuple[tuple[list[Path], list[int]], tuple[list[Path], list[int]], tuple[list[Path], list[int]]]:
    grouped = {0: [], 1: []}
    for path, label in zip(paths, labels, strict=True):
        grouped[label].append(path)
    rng = random.Random(RANDOM_STATE)
    for class_paths in grouped.values():
        rng.shuffle(class_paths)
    if max_images is not None:
        per_class = max(10, max_images // 2)
        grouped = {label: class_paths[:per_class] for label, class_paths in grouped.items()}

    splits: list[tuple[list[Path], list[int]]] = []
    for start_ratio, end_ratio in ((0.0, 0.8), (0.8, 0.9), (0.9, 1.0)):
        split_paths: list[Path] = []
        split_labels: list[int] = []
        for label in (0, 1):
            class_paths = grouped[label]
            start = int(len(class_paths) * start_ratio)
            end = int(len(class_paths) * end_ratio)
            selected = class_paths[start:end]
            split_paths.extend(selected)
            split_labels.extend([label] * len(selected))
        combined = list(zip(split_paths, split_labels, strict=True))
        rng.shuffle(combined)
        splits.append(([item[0] for item in combined], [item[1] for item in combined]))
    return splits[0], splits[1], splits[2]


def decode_resize(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, tf.cast(label, tf.float32)


def make_dataset(paths: Sequence[Path], labels: Sequence[int], training: bool) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices(([str(path) for path in paths], list(labels)))
    if training:
        dataset = dataset.shuffle(min(len(paths), 4096), seed=RANDOM_STATE, reshuffle_each_iteration=True)
    dataset = dataset.map(decode_resize, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model(weights: str | None = "imagenet") -> keras.Model:
    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=RANDOM_STATE),
        keras.layers.RandomRotation(0.05, seed=RANDOM_STATE),
    ], name="augmentation")
    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = augmentation(inputs)
    x = backbone(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.25, seed=RANDOM_STATE)(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="dog_probability")(x)
    model = keras.Model(inputs, outputs, name="dogs_vs_cats_efficientnet_b0")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return model


def render_samples(paths: Sequence[Path], labels: Sequence[int], destination: Path) -> None:
    selected: list[tuple[Path, int]] = []
    for label in (0, 1):
        selected.extend([(path, value) for path, value in zip(paths, labels, strict=True) if value == label][:9])
    figure, axes = plt.subplots(4, 5, figsize=(12, 10))
    for axis, (path, label) in zip(axes.flat, selected, strict=False):
        axis.imshow(keras.utils.load_img(path, target_size=IMAGE_SIZE))
        axis.set_title("Dog" if label else "Cat")
        axis.axis("off")
    for axis in axes.flat[len(selected):]:
        axis.axis("off")
    figure.suptitle("Official Dogs vs Cats samples resized to 200×200")
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def calculate_test_metrics(model: keras.Model, dataset: tf.data.Dataset) -> dict[str, float]:
    evaluation = model.evaluate(dataset, verbose=0, return_dict=True)
    probabilities = model.predict(dataset, verbose=0).reshape(-1)
    actual = np.concatenate([labels.numpy() for _images, labels in dataset]).astype(int)
    predicted = (probabilities >= 0.5).astype(int)
    true_positive = int(np.sum((predicted == 1) & (actual == 1)))
    false_positive = int(np.sum((predicted == 1) & (actual == 0)))
    false_negative = int(np.sum((predicted == 0) & (actual == 1)))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "loss": float(evaluation["loss"]),
        "accuracy": float(evaluation["accuracy"]),
        "auc": float(evaluation["auc"]),
        "precision_dog": precision,
        "recall_dog": recall,
    }


def train_project(root: Path, epochs: int = 3, max_images: int | None = None) -> dict[str, Any]:
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    source = root / "data/source/dogs-vs-cats/train"
    paths, labels = discover_images(source)
    train_split, validation_split, test_split = stratified_split(paths, labels, max_images)
    train_paths, train_labels = train_split
    validation_paths, validation_labels = validation_split
    test_paths, test_labels = test_split

    reports = root / "reports"
    models = root / "models"
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    render_samples(paths, labels, reports / "sample_grid.png")

    model = build_model()
    checkpoint = models / "best_dogs_cats.keras"
    history = model.fit(
        make_dataset(train_paths, train_labels, training=True),
        validation_data=make_dataset(validation_paths, validation_labels, training=False),
        epochs=epochs,
        callbacks=[
            keras.callbacks.ModelCheckpoint(checkpoint, monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        ],
        verbose=2,
    )
    best_model = keras.models.load_model(checkpoint)
    test_metrics = calculate_test_metrics(
        best_model, make_dataset(test_paths, test_labels, training=False)
    )
    results: dict[str, Any] = {
        "official_images_found": len(paths),
        "images_used": len(train_paths) + len(validation_paths) + len(test_paths),
        "train_images": len(train_paths),
        "validation_images": len(validation_paths),
        "test_images": len(test_paths),
        "image_size": list(IMAGE_SIZE),
        "architecture": "EfficientNetB0 ImageNet frozen backbone + GAP + Dense(128) + sigmoid",
        "epochs_completed": len(history.history["loss"]),
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
        "test": test_metrics,
    }
    (reports / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-images", type=int, default=None)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    print(json.dumps(train_project(project_root, args.epochs, args.max_images), indent=2))
