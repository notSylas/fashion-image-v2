"""Model architectures: a custom CNN trained from scratch, and a MobileNetV2
transfer-learning model adapted for 28x28 grayscale input.
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

from src.config import (
    AUGMENTATION_ROTATION,
    AUGMENTATION_TRANSLATION,
    AUGMENTATION_ZOOM,
    IMG_SIZE,
    MOBILENET_INPUT_SIZE,
    NUM_CHANNELS,
    NUM_CLASSES,
)


def _augmentation_layers():
    """Fresh augmentation layer instances (a model can't reuse layers built for another).

    Keras preprocessing layers like these are active only when called with
    training=True, which model.fit() does automatically -- at inference
    (predict/evaluate, and in app.py) they're a no-op passthrough.
    """
    return [
        layers.RandomRotation(AUGMENTATION_ROTATION, name="aug_rotation"),
        layers.RandomTranslation(
            AUGMENTATION_TRANSLATION, AUGMENTATION_TRANSLATION, name="aug_translation"
        ),
        layers.RandomZoom(AUGMENTATION_ZOOM, name="aug_zoom"),
    ]


def build_custom_cnn():
    """Three-block Conv2D/MaxPooling CNN with a dropout-regularized dense head."""
    model = models.Sequential(
        [
            layers.Input(shape=(IMG_SIZE, IMG_SIZE, NUM_CHANNELS)),
            *_augmentation_layers(),
            layers.Conv2D(32, (3, 3), activation="relu", name="conv1"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", name="conv2"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", name="conv3"),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="custom_cnn",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_mobilenet_tl():
    """MobileNetV2 with frozen ImageNet weights and a new classification head.

    Fashion-MNIST is 28x28 grayscale but MobileNetV2 requires >=96x96 with
    3 channels, so the resize and grayscale-to-RGB conversion happen inside
    the model graph (Resizing + Concatenate) rather than as an offline
    preprocessing step -- this keeps the saved model self-contained.
    """
    base_model = MobileNetV2(
        input_shape=(MOBILENET_INPUT_SIZE, MOBILENET_INPUT_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, NUM_CHANNELS))
    x = inputs
    for aug_layer in _augmentation_layers():
        x = aug_layer(x)
    x = layers.Resizing(MOBILENET_INPUT_SIZE, MOBILENET_INPUT_SIZE)(x)
    x = layers.Concatenate()([x, x, x])
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenet_tl")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
