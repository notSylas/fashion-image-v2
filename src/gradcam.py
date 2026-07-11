"""Grad-CAM: visualize which pixels drove a CNN's prediction.

Implemented against the custom CNN (src/models.py: build_custom_cnn), whose
target conv layer ("conv3") sits directly in the top-level model's layer
list. This is also the model deployed in app.py, so every live prediction
can show its own heatmap.
"""

import matplotlib
import numpy as np
import tensorflow as tf

from src.config import GRADCAM_LAYER_NAME


def make_gradcam_heatmap(img_array, model, layer_name=GRADCAM_LAYER_NAME):
    """Compute a Grad-CAM heatmap for the top predicted class.

    Args:
        img_array: preprocessed input, shape (1, 28, 28, 1).
        model: a compiled Keras model exposing `layer_name`.
        layer_name: name of the conv layer to explain.

    Returns:
        2D numpy array (heatmap height/width match the conv layer's output),
        normalized to [0, 1].
    """
    # Rebuilt as an explicit functional graph (rather than reading model.output
    # directly) because Keras 3 Sequential models don't expose `.output` until
    # the model itself -- not just its layers -- has been called as a whole.
    x = model.inputs[0]
    conv_output_tensor = None
    for layer in model.layers:
        x = layer(x)
        if layer.name == layer_name:
            conv_output_tensor = x
    grad_model = tf.keras.models.Model(inputs=model.inputs[0], outputs=[conv_output_tensor, x])

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_array)
        top_class = tf.argmax(predictions[0])
        top_class_channel = predictions[:, top_class]

    grads = tape.gradient(top_class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(img, heatmap, alpha=0.4):
    """Resize the heatmap to the source image and blend it on top (jet colormap).

    Args:
        img: original grayscale image, shape (28, 28) or (28, 28, 1), values in [0, 1].
        heatmap: output of make_gradcam_heatmap.
        alpha: heatmap opacity in the blend.

    Returns:
        uint8 RGB array, shape (28, 28, 3).
    """
    img = np.squeeze(img)
    heatmap_resized = tf.image.resize(
        heatmap[..., tf.newaxis], (img.shape[0], img.shape[1])
    ).numpy().squeeze()

    jet = matplotlib.colormaps["jet"]
    jet_heatmap = jet(heatmap_resized)[..., :3]

    img_rgb = np.stack([img] * 3, axis=-1)
    overlaid = jet_heatmap * alpha + img_rgb * (1 - alpha)
    return (overlaid * 255).astype("uint8")
