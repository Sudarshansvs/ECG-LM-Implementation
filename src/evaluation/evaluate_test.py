from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    multilabel_confusion_matrix,
    roc_auc_score,
)

from src.models.ecg_encoder import ECGResNet18


LABELS = ["NORM", "CD", "MI", "STTC", "HYP"]
DEVICE = torch.device("cpu")
BATCH_SIZE = 16

CHECKPOINT = Path("checkpoints/ecg_resnet18_best.pt")
OUTPUT = Path("results/metrics")
OUTPUT.mkdir(parents=True, exist_ok=True)


def main():
    X = np.load("data/processed/X_test.npy")
    y = np.load("data/processed/y_test.npy")

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = ECGResNet18().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_probabilities = []
    all_targets = []

    with torch.no_grad():
        for signals, targets in loader:
            logits = model(signals.to(DEVICE))
            probabilities = torch.sigmoid(logits)

            all_probabilities.append(probabilities.numpy())
            all_targets.append(targets.numpy())

    probabilities = np.concatenate(all_probabilities)
    y_true = np.concatenate(all_targets)
    y_pred = (probabilities >= 0.5).astype(int)

    metrics = {
        "test_records": int(len(y_true)),
        "threshold": 0.5,
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "exact_match_accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
    }

    try:
        metrics["macro_roc_auc"] = float(
            roc_auc_score(
                y_true,
                probabilities,
                average="macro",
            )
        )
    except ValueError:
        metrics["macro_roc_auc"] = None

    print("\n===== TEST METRICS =====")
    print(json.dumps(metrics, indent=2))

    print("\n===== PER-CLASS REPORT =====")
    report = classification_report(
        y_true,
        y_pred,
        target_names=LABELS,
        zero_division=0,
        output_dict=True,
    )

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=LABELS,
            zero_division=0,
        )
    )

    print("\n===== MULTILABEL CONFUSION MATRICES =====")
    matrices = multilabel_confusion_matrix(y_true, y_pred)

    for label, matrix in zip(LABELS, matrices):
        print(f"\n{label}\n{matrix}")

    with open(OUTPUT / "test_metrics.json", "w") as f:
        json.dump(
            {
                "overall": metrics,
                "per_class": report,
                "confusion_matrices": matrices.tolist(),
            },
            f,
            indent=2,
        )

    np.save(OUTPUT / "test_probabilities.npy", probabilities)
    np.save(OUTPUT / "test_predictions.npy", y_pred)

    print("\nSaved results to results/metrics/")


if __name__ == "__main__":
    main()
