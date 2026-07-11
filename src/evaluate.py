"""Evaluation plots and reports: accuracy/loss curves, confusion matrix,
classification report, sample-prediction grid, and a model comparison table.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.config import CLASS_NAMES


def plot_training_curves(histories, labels):
    """Side-by-side accuracy and loss curves (train vs val) for one or more models.

    Args:
        histories: list of Keras History objects.
        labels: list of model names, same length as histories.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for history, label in zip(histories, labels):
        axes[0].plot(history.history["accuracy"], label=f"{label} train")
        axes[0].plot(history.history["val_accuracy"], linestyle="--", label=f"{label} val")
        axes[1].plot(history.history["loss"], label=f"{label} train")
        axes[1].plot(history.history["val_loss"], linestyle="--", label=f"{label} val")

    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """Seaborn heatmap confusion matrix over the 10 Fashion-MNIST classes."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    return fig


def print_classification_report(y_true, y_pred):
    """Precision/recall/F1 per class via sklearn."""
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))


def plot_sample_predictions(X_test, y_true, y_pred, n=16, seed=42):
    """n-image grid (default 4x4): true vs predicted label, green=correct/red=wrong."""
    rng = np.random.default_rng(seed)
    grid_size = int(np.sqrt(n))
    indices = rng.choice(len(X_test), size=n, replace=False)

    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(X_test[idx].squeeze(), cmap="gray")
        correct = y_true[idx] == y_pred[idx]
        color = "green" if correct else "red"
        ax.set_title(
            f"True: {CLASS_NAMES[y_true[idx]]}\nPred: {CLASS_NAMES[y_pred[idx]]}",
            color=color,
            fontsize=9,
        )
        ax.axis("off")

    plt.tight_layout()
    return fig


def build_comparison_table(results):
    """Build a comparison DataFrame from per-model result dicts.

    Args:
        results: list of dicts, each with keys: name, test_accuracy,
            num_params, training_time_sec.
    """
    return pd.DataFrame(results).set_index("name")
