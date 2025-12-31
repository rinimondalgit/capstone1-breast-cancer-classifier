import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import tensorflow as tf


LABELS = ["normal", "benign", "malignant"]


@dataclass
class Config:
    input_dir: str
    out_tflite: str
    img_size: int = 224
    batch_size: int = 32
    seed: int = 42
    epochs_head: int = 6
    epochs_finetune: int = 6
    finetune_at: int = 140  # unfreeze from this layer index in ResNet50


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def is_mask_file(p: Path) -> bool:
    return "mask" in p.name.lower()


def list_images(base: Path) -> List[Tuple[str, int]]:
    items: List[Tuple[str, int]] = []
    for label_idx, label in enumerate(LABELS):
        d = base / label
        if not d.exists():
            raise FileNotFoundError(f"Expected folder not found: {d}")
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]:
                if not is_mask_file(p):
                    items.append((str(p), label_idx))
    if not items:
        raise RuntimeError(f"No images found under {base} (excluding masks).")
    return items


def load_image(path: tf.Tensor, img_size: int) -> tf.Tensor:
    img_bytes = tf.io.read_file(path)
    img = tf.image.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, (img_size, img_size))
    img = tf.cast(img, tf.float32)
    return img


def make_dataset(
    paths: List[str],
    labels: List[int],
    img_size: int,
    batch_size: int,
    training: bool,
    seed: int,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

    def _map(p, y):
        x = load_image(p, img_size)
        x = tf.keras.applications.resnet.preprocess_input(x)
        return x, tf.one_hot(y, depth=len(LABELS))

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        aug = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.08),
                tf.keras.layers.RandomZoom(0.1),
            ],
            name="augment",
        )

        def _aug(x, y):
            return aug(x, training=True), y

        ds = ds.map(_aug, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(img_size: int) -> tf.keras.Model:
    base = tf.keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3),
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(LABELS), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    return model


def compile_model(model: tf.keras.Model, lr: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def export_tflite(model: tf.keras.Model, out_path: str) -> None:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(tflite_model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", required=True, help="Dataset root, e.g. ./data/full")
    ap.add_argument("-o", "--output", required=True, help="Output TFLite path, e.g. ./models/model.tflite")
    args = ap.parse_args()

    cfg = Config(input_dir=args.input, out_tflite=args.output)
    set_seeds(cfg.seed)

    base = Path(cfg.input_dir)
    items = list_images(base)
    paths = [p for p, _ in items]
    y = [yy for _, yy in items]

    # train/val/test split
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        paths, y, test_size=0.30, random_state=cfg.seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=cfg.seed, stratify=y_tmp
    )

    train_ds = make_dataset(X_train, y_train, cfg.img_size, cfg.batch_size, True, cfg.seed)
    val_ds = make_dataset(X_val, y_val, cfg.img_size, cfg.batch_size, False, cfg.seed)
    test_ds = make_dataset(X_test, y_test, cfg.img_size, cfg.batch_size, False, cfg.seed)

    model = build_model(cfg.img_size)
    compile_model(model, lr=1e-3)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_accuracy"),
    ]

    print("Training classification head...")
    model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs_head, callbacks=callbacks)

    # Fine-tune
    base_model = model.get_layer(index=1)  # the ResNet50 base
    base_model.trainable = True
    for i, layer in enumerate(base_model.layers):
        layer.trainable = i >= cfg.finetune_at

    compile_model(model, lr=1e-5)

    print("Fine-tuning...")
    model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs_finetune, callbacks=callbacks)

    print("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test accuracy: {test_acc:.4f}")

    # Save outputs
    out_dir = Path(cfg.out_tflite).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    keras_path = str(out_dir / "breast_cancer_classifier.keras")
    labels_path = str(out_dir / "labels.json")

    model.save(keras_path)
    export_tflite(model, cfg.out_tflite)

    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump({"labels": LABELS}, f, indent=2)

    print("Saved:")
    print(f"- {keras_path}")
    print(f"- {cfg.out_tflite}")
    print(f"- {labels_path}")


if __name__ == "__main__":
    main()
