"""Central configuration: paths, hyperparameters, class names, and the random seed.

Keeping these in one place means every module (data, models, train, evaluate,
the notebook, and app.py) agrees on the same values instead of redefining them.
"""

from pathlib import Path

import tensorflow as tf

# On this machine, TensorFlow-ROCm (AMD GPU) grabbing a large VRAM block
# upfront and then building a second model in the same process caused a
# GPU command-buffer exhaustion crash that took down the whole system
# (kernel log: "Not enough memory for command submission" -> GPU reset).
# Incremental allocation avoids it. This runs at import time, before any
# model-building code touches the GPU, since src.config is imported first
# everywhere (notebook, app.py, tests).
for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)

# Reproducibility
SEED = 42

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "model"
CUSTOM_CNN_PATH = MODEL_DIR / "fashion_cnn.h5"
MOBILENET_PATH = MODEL_DIR / "fashion_mobilenet.h5"

# Dataset
IMG_SIZE = 28
NUM_CHANNELS = 1
NUM_CLASSES = 10
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Training hyperparameters
BATCH_SIZE = 64
VALIDATION_SPLIT = 0.2

CUSTOM_CNN_EPOCHS = 25
MOBILENET_EPOCHS = 15
MOBILENET_INPUT_SIZE = 96  # minimum accepted by MobileNetV2

# Callback settings
# Augmented training makes val_loss noisier epoch-to-epoch than unaugmented training,
# so a patience of 3 was triggering early stopping before the model had converged.
# Patience raised to give it room to settle.
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 2
REDUCE_LR_FACTOR = 0.5

# Data augmentation (active only during model.fit(); a no-op at inference/predict).
# Kept deliberately mild: Fashion-MNIST images are small (28x28), centered, icon-like
# garment silhouettes, not natural photos. The "textbook" augmentation strengths used
# for natural-image datasets (e.g. 18 degree rotation, 10% shift/zoom) were tried first
# and measurably hurt accuracy here (Custom CNN 91.06% -> 86.53%, MobileNetV2 89.23% ->
# 80.83%) -- large geometric distortion destroys the fine silhouette details (e.g.
# sandal straps, sneaker vs. ankle boot outline) that these tiny icons depend on, and
# the early-stopping budget isn't enough to converge past that added noise. These
# smaller values are a deliberately conservative middle ground between "no augmentation"
# and that failed attempt.
AUGMENTATION_ROTATION = 0.015       # fraction of 2*pi (~5.4 degrees)
AUGMENTATION_TRANSLATION = 0.04     # fraction of image size, height & width
AUGMENTATION_ZOOM = 0.04            # fraction of image size

# MobileNetV2 fine-tuning: unfreeze the top N layers of the frozen base and
# continue training briefly at a low learning rate, after the initial
# frozen-base training phase.
MOBILENET_FINETUNE_PATH = MODEL_DIR / "fashion_mobilenet_finetuned.h5"
FINE_TUNE_UNFREEZE_LAYERS = 30
FINE_TUNE_EPOCHS = 5
FINE_TUNE_LEARNING_RATE = 1e-5

# Grad-CAM targets the last conv layer of the custom CNN (see src/models.py).
GRADCAM_LAYER_NAME = "conv3"
