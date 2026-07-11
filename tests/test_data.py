import numpy as np

from src.config import IMG_SIZE, NUM_CHANNELS
from src.data import preprocess


def test_preprocess_shape():
    raw = np.random.randint(0, 256, size=(5, 28, 28), dtype=np.uint8)
    out = preprocess(raw)
    assert out.shape == (5, IMG_SIZE, IMG_SIZE, NUM_CHANNELS)


def test_preprocess_value_range():
    raw = np.random.randint(0, 256, size=(1, 28, 28), dtype=np.uint8)
    raw[0, 0, 0] = 0
    raw[0, 0, 1] = 255
    out = preprocess(raw)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_preprocess_dtype():
    raw = np.random.randint(0, 256, size=(2, 28, 28), dtype=np.uint8)
    out = preprocess(raw)
    assert out.dtype == np.float32
