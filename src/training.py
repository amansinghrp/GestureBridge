from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf


def train_image_classifier(
    dataset_dir: Path,
    model_out: Path,
    labels_out: Path,
    img_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    epochs: int = 10,
    validation_split: float = 0.2,
    use_strong_augmentation: bool = False,
) -> None:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    if validation_split and validation_split > 0:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            dataset_dir,
            validation_split=validation_split,
            subset="training",
            seed=1337,
            image_size=img_size,
            batch_size=batch_size,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            dataset_dir,
            validation_split=validation_split,
            subset="validation",
            seed=1337,
            image_size=img_size,
            batch_size=batch_size,
        )
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            dataset_dir,
            image_size=img_size,
            batch_size=batch_size,
            shuffle=True,
            seed=1337,
        )
        val_ds = None

    class_names = train_ds.class_names
    labels_out.parent.mkdir(parents=True, exist_ok=True)
    with labels_out.open("w", encoding="utf-8") as f:
        json.dump({"labels": class_names}, f, indent=2)

    if use_strong_augmentation:
        data_augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.08),
                tf.keras.layers.RandomZoom(0.2),
                tf.keras.layers.RandomTranslation(0.1, 0.1),
                tf.keras.layers.RandomContrast(0.2),
            ]
        )
    else:
        data_augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.05),
                tf.keras.layers.RandomZoom(0.1),
            ]
        )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=img_size + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=img_size + (3,))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(train_ds, validation_data=val_ds, epochs=epochs)

    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_out)
