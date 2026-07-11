"""Training loop shared by both models: standard callback stack + timing."""

import gc
import time

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    FINE_TUNE_LEARNING_RATE,
    FINE_TUNE_UNFREEZE_LAYERS,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
    VALIDATION_SPLIT,
)


def get_callbacks(checkpoint_path):
    """Standard callback stack: stop on plateau, keep best weights, decay LR."""
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
        ),
    ]


def train_model(model, X_train, y_train, epochs, checkpoint_path):
    """Fit a model with the standard callback stack, returning (history, elapsed_seconds).

    The model is saved to checkpoint_path as a side effect (best val_loss epoch,
    via ModelCheckpoint), so callers don't need a separate model.save() call.
    """
    start = time.time()
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=get_callbacks(checkpoint_path),
    )
    elapsed = time.time() - start
    return history, elapsed


def fine_tune_mobilenet(model, unfreeze_layers=FINE_TUNE_UNFREEZE_LAYERS, learning_rate=FINE_TUNE_LEARNING_RATE):
    """Unfreeze the top `unfreeze_layers` of the nested MobileNetV2 base and
    recompile at a low learning rate, in place, ready for a few more epochs
    of continued training. Call this after the initial frozen-base training.
    """
    base_model = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    base_model.trainable = True
    for layer in base_model.layers[:-unfreeze_layers]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def clear_gpu_session():
    """Clear the Keras session and collect garbage between training two models.

    On this project's AMD/ROCm setup, building a second model while the
    first's GPU context was still resident caused a GPU command-buffer
    crash (see src/config.py). Callers must `del` their own model reference(s)
    first -- this function can't drop references it doesn't hold -- then call
    this before building the next model.
    """
    tf.keras.backend.clear_session()
    gc.collect()
