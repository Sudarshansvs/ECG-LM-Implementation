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
THRESHOLD = 0.5

MODELS = {
    "baseline": Path("checkpoints/ecg_resnet18_best.pt"),
    "weighted": Path("checkpoints/ecg_resnet18_weighted_best.pt"),
}

OUTPUT = Path("results/metrics")
OUTPUT.mkdir(parents=True, exist_ok=True)


def get_probabilities(checkpoint_path, loader):
    model = ECGResNet18().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    probabilities = []

    with torch.no_grad():
        for signals, _ in loader:
            logits = model(signals.to(DEVICE))
            probabilities.append(torch.sigmoid(logits).numpy())

    return np.concatenate(probabilities, axis=0)


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= THRESHOLD).astype(int)

    try:
        macro_auc = float(
            roc_auc_score(y_true, probabilities, average="macro")
        )
    except ValueError:
        macro_auc = None

    return {
        "threshold": THRESHOLD,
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
        "macro_roc_auc": macro_auc,
        "per_class": classification_report(
            y_true,
            predictions,
            target_names=LABELS,
            zero_division=0,
            output_dict=True,
        ),
    }


def main():
    X = np.load("data/processed/X_val.npy")
    y_true = np.load("data/processed/y_val.npy")

    print("Validation signals:", X.shape)
    print("Validation labels:", y_true.shape)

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

    results = {}

    for model_name, checkpoint_path in MODELS.items():
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        print(f"\nEvaluating {model_name}: {checkpoint_path}")
        probabilities = get_probabilities(checkpoint_path, loader)
        metrics = calculate_metrics(y_true, probabilities)

        results[model_name] = metrics

        np.save(
            OUTPUT / f"{model_name}_validation_probabilities.npy",
            probabilities,
        )

        print(
            f"{model_name}: "
            f"Macro F1={metrics['macro_f1']:.4f}, "
            f"Precision={metrics['macro_precision']:.4f}, "
            f"Recall={metrics['macro_recall']:.4f}, "
            f"ROC-AUC={metrics['macro_roc_auc']:.4f}"
        )

        print("\nPer-class report:")
        for label in LABELS:
            row = metrics["per_class"][label]
            print(
                f"{label:6s} "
                f"P={row['precision']:.3f} "
                f"R={row['recall']:.3f} "
                f"F1={row['f1-score']:.3f}"
            )

    comparison = {
        "validation_records": int(len(y_true)),
        "labels": LABELS,
        "results": results,
    }

    output_path = OUTPUT / "baseline_vs_weighted_validation.json"
    with open(output_path, "w") as f:
        json.dump(comparison, f, indent=2)

    print("\n===== VALIDATION COMPARISON =====")
    print(f"{'Metric':25s} {'Baseline':>12s} {'Weighted':>12s}")
    print("-" * 52)

    for metric in [
        "macro_f1",
        "macro_precision",
        "macro_recall",
        "micro_f1",
        "exact_match_accuracy",
        "macro_roc_auc",
    ]:
        baseline = results["baseline"][metric]
        weighted = results["weighted"][metric]

        print(
            f"{metric:25s} "
            f"{baseline if baseline is not None else float('nan'):12.4f} "
            f"{weighted if weighted is not None else float('nan'):12.4f}"
        )

    print(f"\nSaved comparison to: {output_path}")


if __name__ == "__main__":
    main()
