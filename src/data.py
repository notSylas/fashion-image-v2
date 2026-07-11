"""Loading and preprocessing for Fashion-MNIST."""

import numpy as np
from tensorflow.keras.datasets import fashion_mnist

from src.config import IMG_SIZE, NUM_CHANNELS


def load_data():
    """Load the raw Fashion-MNIST train/test split.

    Returns:
        (X_train, y_train), (X_test, y_test) as uint8 arrays, images shaped
        (N, 28, 28) and labels shaped (N,).
    """
    return fashion_mnist.load_data()


def preprocess(X):
    """Scale pixel values to [0, 1] and add the channel dimension for Conv2D.

    Args:
        X: uint8 array of shape (N, 28, 28).

    Returns:
        float32 array of shape (N, 28, 28, 1).
    """
    X = X.astype("float32") / 255.0
    return X.reshape(-1, IMG_SIZE, IMG_SIZE, NUM_CHANNELS)


def load_and_preprocess():
    """Convenience wrapper: load raw data and return it preprocessed."""
    (X_train, y_train), (X_test, y_test) = load_data()
    return (preprocess(X_train), y_train), (preprocess(X_test), y_test)
