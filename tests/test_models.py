import numpy as np
import pytest

from src.config import FINE_TUNE_UNFREEZE_LAYERS, NUM_CLASSES
from src.models import build_custom_cnn, build_mobilenet_tl
from src.train import fine_tune_mobilenet


@pytest.fixture
def dummy_batch():
    return np.random.rand(2, 28, 28, 1).astype("float32")


def test_custom_cnn_output_shape(dummy_batch):
    model = build_custom_cnn()
    preds = model.predict(dummy_batch, verbose=0)
    assert preds.shape == (2, NUM_CLASSES)


def test_custom_cnn_output_is_probability_distribution(dummy_batch):
    model = build_custom_cnn()
    preds = model.predict(dummy_batch, verbose=0)
    assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-5)


def test_mobilenet_tl_output_shape(dummy_batch):
    model = build_mobilenet_tl()
    preds = model.predict(dummy_batch, verbose=0)
    assert preds.shape == (2, NUM_CLASSES)


def test_mobilenet_tl_base_is_frozen():
    model = build_mobilenet_tl()
    base_model = model.get_layer("mobilenetv2_1.00_96")
    assert base_model.trainable is False


def test_fine_tune_mobilenet_unfreezes_top_layers_only():
    model = build_mobilenet_tl()
    fine_tune_mobilenet(model)
    base_model = model.get_layer("mobilenetv2_1.00_96")
    assert base_model.trainable is True
    trainable_sublayers = sum(layer.trainable for layer in base_model.layers)
    assert trainable_sublayers == FINE_TUNE_UNFREEZE_LAYERS


def test_fine_tune_mobilenet_preserves_output_shape(dummy_batch):
    model = build_mobilenet_tl()
    fine_tune_mobilenet(model)
    preds = model.predict(dummy_batch, verbose=0)
    assert preds.shape == (2, NUM_CLASSES)
