
from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)

from src.models.ecg_encoder import ECGResNet18


# Reproducibility
SEED = 42
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")

CLASSES = ["NORM", "CD", "MI", "STTC", "HYP"]

# Separate outputs: baseline files remain untouched.
CHECKPOINT_PATH = Path(
    "checkpoints/ecg_resnet18_weighted_best.pt"
)

HISTORY_PATH = Path(
    "results/metrics/weighted_training_history.json"
)

METRICS_PATH = Path(
    "results/metrics/weighted_validation_metrics.json"
)

CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(split):
    X = np.load(f"data/processed/X_{split}.npy")
    y = np.load(f"data/processed/y_{split}.npy")

    return TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )


def calculate_pos_weights(train_dataset):
    """
    Calculate negative/positive ratio from training labels only.
    Cap weights at 5 to avoid excessively large positive weights.
    """
    y = train_dataset.tensors[1].numpy()

    positives = y.sum(axis=0)
    negatives = len(y) - positives

    weights = negatives / np.maximum(positives, 1)

    weights = np.clip(weights, 1.0, 5.0)

    return torch.tensor(weights, dtype=torch.float32)


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    all_targets = []
    all_probabilities = []

    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(signals)
            loss = criterion(logits, targets)

            total_loss += loss.item() * signals.size(0)

            probabilities = torch.sigmoid(logits)

            all_targets.append(targets.cpu().numpy())
            all_probabilities.append(probabilities.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probabilities)

    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0,
            )
        ),
        "exact_match_accuracy": float(
            np.all(y_true == y_pred, axis=1).mean()
        ),
        "per_class": classification_report(
            y_true,
            y_pred,
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        ),
    }

    try:
        metrics["macro_roc_auc"] = float(
            roc_auc_score(
                y_true,
                y_prob,
                average="macro",
            )
        )
    except ValueError:
        metrics["macro_roc_auc"] = None

    return metrics


def main():
    set_seed(SEED)
    torch.set_num_threads(4)

    train_dataset = load_split("train")
    val_dataset = load_split("val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    pos_weights = calculate_pos_weights(train_dataset)

    print("Device:", DEVICE)
    print("Training records:", len(train_dataset))
    print("Validation records:", len(val_dataset))

    print("\nPositive class weights:")
    for name, weight in zip(CLASSES, pos_weights.tolist()):
        print(f"{name}: {weight:.3f}")

    model = ECGResNet18().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weights.to(DEVICE)
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for signals, targets in train_loader:
            signals = signals.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            logits = model(signals)
            loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * signals.size(0)

        train_loss = running_loss / len(train_dataset)

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
        )

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **val_metrics,
        }

        history.append(record)

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS}"
            f" | train_loss={train_loss:.4f}"
            f" | val_loss={val_metrics['loss']:.4f}"
            f" | macro_f1={val_metrics['macro_f1']:.4f}"
            f" | macro_recall={val_metrics['macro_recall']:.4f}"
        )

        # Select checkpoint using validation macro F1.
        # Use validation loss to break ties.
        better_f1 = val_metrics["macro_f1"] > best_val_f1
        tied_but_lower_loss = (
            val_metrics["macro_f1"] == best_val_f1
            and val_metrics["loss"] < best_val_loss
        )

        if better_f1 or tied_but_lower_loss:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_loss = val_metrics["loss"]

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "pos_weights": pos_weights,
                    "seed": SEED,
                },
                CHECKPOINT_PATH,
            )

            print("Saved new best weighted checkpoint.")

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    with open(METRICS_PATH, "w") as f:
        json.dump(
            {
                "selection_metric": "validation_macro_f1",
                "best_epoch": torch.load(
                    CHECKPOINT_PATH,
                    map_location="cpu",
                    weights_only=False,
                )["epoch"],
                "best_validation_metrics": max(
                    history,
                    key=lambda item: item["macro_f1"],
                ),
                "positive_weights": pos_weights.tolist(),
            },
            f,
            indent=2,
        )

    print("\nWeighted training complete.")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("History:", HISTORY_PATH)
    print("Metrics:", METRICS_PATH)


if __name__ == "__main__":
    main()
