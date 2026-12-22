from pathlib import Path
import json
import csv

METRICS = Path("results/metrics")


def load_json(filename):
    with open(METRICS / filename) as f:
        return json.load(f)


baseline_val = load_json("baseline_vs_weighted_validation.json")
baseline_test = load_json("test_metrics.json")
weighted_test = load_json("weighted_test_metrics.json")

rows = []

# Validation comparison
for model in ["baseline", "weighted"]:
    metrics = baseline_val["results"][model]
    rows.append({
        "split": "validation",
        "model": model,
        "threshold": "0.5",
        "macro_f1": metrics["macro_f1"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_roc_auc": metrics["macro_roc_auc"],
    })

# Baseline test
metrics = baseline_test["overall"]
rows.append({
    "split": "test",
    "model": "baseline",
    "threshold": "0.5",
    "macro_f1": metrics["macro_f1"],
    "macro_precision": metrics["macro_precision"],
    "macro_recall": metrics["macro_recall"],
    "macro_roc_auc": metrics["macro_roc_auc"],
})

# Weighted test, fixed threshold
metrics = weighted_test["results"]["fixed_threshold_0.5"]
rows.append({
    "split": "test",
    "model": "weighted",
    "threshold": "0.5",
    "macro_f1": metrics["macro_f1"],
    "macro_precision": metrics["macro_precision"],
    "macro_recall": metrics["macro_recall"],
    "macro_roc_auc": metrics["macro_roc_auc"],
})

# Weighted test, validation-tuned thresholds
metrics = weighted_test["results"]["validation_tuned_thresholds"]
rows.append({
    "split": "test",
    "model": "weighted",
    "threshold": "validation_tuned",
    "macro_f1": metrics["macro_f1"],
    "macro_precision": metrics["macro_precision"],
    "macro_recall": metrics["macro_recall"],
    "macro_roc_auc": metrics["macro_roc_auc"],
})

output = METRICS / "experiment_comparison.csv"

with open(output, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("EXPERIMENT COMPARISON")
print("-" * 85)
print(
    f"{'Split':12s} {'Model':12s} {'Threshold':20s} "
    f"{'Macro F1':>10s} {'Precision':>10s} {'Recall':>10s} {'AUC':>10s}"
)

for row in rows:
    print(
        f"{row['split']:12s} "
        f"{row['model']:12s} "
        f"{row['threshold']:20s} "
        f"{row['macro_f1']:10.4f} "
        f"{row['macro_precision']:10.4f} "
        f"{row['macro_recall']:10.4f} "
        f"{row['macro_roc_auc']:10.4f}"
    )

print(f"\nSaved: {output}")
