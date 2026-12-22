from pathlib import Path
import json
import torch

from src.models.ecg_text_alignment import ECGTextAlignmentModel
from src.training.train_ecg_text_alignment import (
    ECGTextDataset,
    retrieval_metrics,
)

torch.manual_seed(42)

checkpoint_path = Path(
    "checkpoints/ecg_text_alignment_best.pt"
)

# Load validation data.
val_dataset = ECGTextDataset("val")

# 1. Random, untrained projection heads.
random_model = ECGTextAlignmentModel(
    "checkpoints/ecg_resnet18_weighted_best.pt"
)

random_model.eval()
random_metrics = retrieval_metrics(random_model, val_dataset)

# 2. Trained projection heads from best checkpoint.
trained_model = ECGTextAlignmentModel(
    "checkpoints/ecg_resnet18_weighted_best.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False,
)

trained_model.load_state_dict(
    checkpoint["model_state_dict"]
)

trained_model.eval()
trained_metrics = retrieval_metrics(trained_model, val_dataset)

print("\n===== VALIDATION RETRIEVAL COMPARISON =====")
print("Best checkpoint epoch:", checkpoint["epoch"])

for name, metrics in [
    ("Random initialization", random_metrics),
    ("Trained alignment", trained_metrics),
]:
    print(f"\n{name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

print("\n===== IMPROVEMENT =====")

for metric in random_metrics:
    difference = trained_metrics[metric] - random_metrics[metric]
    print(f"{metric}: {difference:+.4f}")

output = {
    "best_epoch": checkpoint["epoch"],
    "random_initialization": random_metrics,
    "trained_alignment": trained_metrics,
}

output_path = Path(
    "results/metrics/alignment_baseline_comparison.json"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    json.dump(output, f, indent=2)

print("\nSaved:", output_path)
