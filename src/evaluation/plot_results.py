import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import multilabel_confusion_matrix

LABELS = ["NORM", "CD", "MI", "STTC", "HYP"]

METRICS_DIR = Path("results/metrics")
PLOT_DIR = Path("results/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def plot_training_history():
    with open(METRICS_DIR / "training_history.json") as f:
        history = json.load(f)

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["loss"] for row in history]
    val_f1 = [row["macro_f1"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, marker="o", label="Train loss")
    axes[0].plot(epochs, val_loss, marker="o", label="Validation loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].set_xticks(epochs)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, val_f1, marker="o")
    axes[1].set_title("Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "training_curves.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()


def plot_confusion_matrices():
    y_true = np.load("data/processed/y_test.npy")
    y_pred = np.load(METRICS_DIR / "test_predictions.npy")

    matrices = multilabel_confusion_matrix(y_true, y_pred)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))

    for i, (label, matrix) in enumerate(zip(LABELS, matrices)):
        ax = axes[i]
        image = ax.imshow(matrix, interpolation="nearest")

        ax.set_title(label)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    str(matrix[row, col]),
                    ha="center",
                    va="center",
                )

    fig.suptitle("PTB-XL Test Fold: Per-Class Confusion Matrices")
    plt.tight_layout()
    plt.savefig(
        PLOT_DIR / "test_confusion_matrices.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close()


if __name__ == "__main__":
    plot_training_history()
    plot_confusion_matrices()
    print("Plots saved in:", PLOT_DIR)
