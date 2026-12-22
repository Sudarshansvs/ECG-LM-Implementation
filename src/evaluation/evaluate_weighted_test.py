from pathlib import Path
import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    roc_auc_score,
    accuracy_score,
)

from src.models.ecg_encoder import ECGResNet18

LABELS = ["NORM", "CD", "MI", "STTC", "HYP"]
DEVICE = torch.device("cpu")
BATCH_SIZE = 16

CHECKPOINT = Path("checkpoints/ecg_resnet18_weighted_best.pt")
OUTPUT = Path("results/metrics")
OUTPUT.mkdir(parents=True, exist_ok=True)


def evaluate(y_true, probabilities, thresholds):
    predictions = (probabilities >= thresholds).astype(int)

    try:
        auc = float(
            roc_auc_score(y_true, probabilities, average="macro")
        )
    except ValueError:
        auc = None

    return {
        "thresholds": thresholds.tolist(),
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "macro_precision": float(
            precision_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, predictions, average="macro", zero_division=0)
        ),
        "micro_f1": float(
            f1_score(y_true, predictions, average="micro", zero_division=0)
        ),
        "exact_match_accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "macro_roc_auc": auc,
        "per_class": classification_report(
            y_true,
            predictions,
            target_names=LABELS,
            zero_division=0,
            output_dict=True,
        ),
    }


def main():
    X = np.load("data/processed/X_test.npy")
    y_true = np.load("data/processed/y_test.npy")

    print("Test signals:", X.shape)
    print("Test labels:", y_true.shape)

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y_true, dtype=torch.float32),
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

    with torch.no_grad():
        for signals, _ in loader:
            logits = model(signals.to(DEVICE))
            all_probabilities.append(torch.sigmoid(logits).numpy())

    probabilities = np.concatenate(all_probabilities)

    # Configuration A: fixed threshold
    fixed_thresholds = np.full(len(LABELS), 0.5)

    # Configuration B: thresholds selected on validation data
    with open(OUTPUT / "validation_threshold_analysis.json") as f:
        threshold_data = json.load(f)

    tuned_thresholds = np.array([
        threshold_data["results"]["weighted"][label]
        ["best_validation_threshold"]["threshold"]
        for label in LABELS
    ])

    results = {
        "fixed_threshold_0.5": evaluate(
            y_true, probabilities, fixed_thresholds
        ),
        "validation_tuned_thresholds": evaluate(
            y_true, probabilities, tuned_thresholds
        ),
    }

    for name, metrics in results.items():
        print(f"\n===== {name.upper()} =====")
        print(
            f"Macro F1: {metrics['macro_f1']:.4f} | "
            f"Precision: {metrics['macro_precision']:.4f} | "
            f"Recall: {metrics['macro_recall']:.4f} | "
            f"ROC-AUC: {metrics['macro_roc_auc']:.4f}"
        )

        for label in LABELS:
            row = metrics["per_class"][label]
            print(
                f"{label:6s} "
                f"P={row['precision']:.3f} "
                f"R={row['recall']:.3f} "
                f"F1={row['f1-score']:.3f}"
            )

    output = {
        "model": "class_weighted_ECGResNet18",
        "checkpoint": str(CHECKPOINT),
        "test_records": int(len(y_true)),
        "threshold_selection": "validation_only",
        "results": results,
    }

    with open(OUTPUT / "weighted_test_metrics.json", "w") as f:
        json.dump(output, f, indent=2)

    np.save(OUTPUT / "weighted_test_probabilities.npy", probabilities)

    print("\nSaved results to results/metrics/weighted_test_metrics.json")


if __name__ == "__main__":
    main()