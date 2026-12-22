from pathlib import Path
import json

import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)

LABELS = ["NORM", "CD", "MI", "STTC", "HYP"]
OUTPUT = Path("results/metrics")

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.025), 3)

MODELS = [
    "baseline",
    "weighted",
]


def calculate_class_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
    }


def main():
    y_true = np.load("data/processed/y_val.npy")
    results = {}

    for model_name in MODELS:
        probability_path = (
            OUTPUT / f"{model_name}_validation_probabilities.npy"
        )
        probabilities = np.load(probability_path)

        model_results = {}

        print(f"\n===== {model_name.upper()} =====")
        print(
            f"{'Class':8s} {'0.5 F1':>10s} "
            f"{'Best F1':>10s} {'Threshold':>12s} "
            f"{'Precision':>12s} {'Recall':>10s}"
        )
        print("-" * 68)

        for index, label in enumerate(LABELS):
            class_true = y_true[:, index]
            class_probabilities = probabilities[:, index]

            default_metrics = calculate_class_metrics(
                class_true,
                class_probabilities,
                0.5,
            )

            candidates = [
                calculate_class_metrics(
                    class_true,
                    class_probabilities,
                    threshold,
                )
                for threshold in THRESHOLDS
            ]

            # Select the threshold with the highest validation F1.
            # If tied, prefer the threshold closest to 0.5.
            best = max(
                candidates,
                key=lambda item: (
                    item["f1"],
                    -abs(item["threshold"] - 0.5),
                ),
            )

            model_results[label] = {
                "default_0.5": default_metrics,
                "best_validation_threshold": best,
            }

            print(
                f"{label:8s} "
                f"{default_metrics['f1']:10.4f} "
                f"{best['f1']:10.4f} "
                f"{best['threshold']:12.3f} "
                f"{best['precision']:12.4f} "
                f"{best['recall']:10.4f}"
            )

        results[model_name] = model_results

    output_path = OUTPUT / "validation_threshold_analysis.json"

    with open(output_path, "w") as f:
        json.dump(
            {
                "selection_data": "validation",
                "threshold_candidates": THRESHOLDS.tolist(),
                "results": results,
            },
            f,
            indent=2,
        )

    print(f"\nSaved threshold analysis to: {output_path}")


if __name__ == "__main__":
    main()
