from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, precision_score, recall_score

from src.models.ecg_encoder import ECGResNet18


SEED = 42
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")

CHECKPOINT_DIR = Path("checkpoints")
METRICS_DIR = Path("results/metrics")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(split):
    X = np.load(f"data/processed/X_{split}.npy")
    y = np.load(f"data/processed/y_{split}.npy")

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    return TensorDataset(X, y)


def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for signals, targets in loader:
            signals = signals.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(signals)
            loss = criterion(logits, targets)

            total_loss += loss.item() * signals.size(0)

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).int()

            all_targets.append(targets.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_predictions)

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "exact_match_accuracy": float(
            np.all(y_true == y_pred, axis=1).mean()
        ),
    }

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

    model = ECGResNet18().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_val_loss = float("inf")
    history = []

    print("Device:", DEVICE)
    print("Training records:", len(train_dataset))
    print("Validation records:", len(val_dataset))
    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))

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
        val_metrics = evaluate(model, val_loader, criterion)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **val_metrics,
        }
        history.append(record)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "seed": SEED,
                },
                CHECKPOINT_DIR / "ecg_resnet18_best.pt",
            )

    with open(METRICS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\nTraining complete.")
    print("Best checkpoint: checkpoints/ecg_resnet18_best.pt")
    print("History: results/metrics/training_history.json")


if __name__ == "__main__":
    main()
