import os
import csv
import json
import numpy as np
import torch

from src.models.ecg_encoder import ECGResNet18

BASE = "data/processed/full"
OUT = "experiments/stage2_multisample"

os.makedirs(OUT, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Load existing trained encoder without modifying its checkpoint.
checkpoint = torch.load(
    "checkpoints/ecg_resnet18_weighted_best.pt",
    map_location=device,
    weights_only=False
)

encoder = ECGResNet18()
encoder.load_state_dict(checkpoint["model_state_dict"])
encoder.to(device)
encoder.eval()

def load_pairs(split, count):
    path = f"{BASE}/text_pairs/{split}_pairs.csv"

    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))[:count]

    signals = np.load(f"{BASE}/X_{split}.npy", mmap_mode="r")

    positions = [int(row["position"]) for row in rows]
    ecgs = np.asarray(signals[positions], dtype=np.float32)

    with torch.no_grad():
        features = encoder.forward_features(
            torch.from_numpy(ecgs).to(device)
        )

    return (
        features.cpu().numpy(),
        rows
    )

train_features, train_rows = load_pairs("train", 4)
val_features, val_rows = load_pairs("val", 2)

np.save(f"{OUT}/train_features.npy", train_features)
np.save(f"{OUT}/val_features.npy", val_features)

for split, rows in [
    ("train", train_rows),
    ("val", val_rows)
]:
    with open(f"{OUT}/{split}_pairs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

print("Device:", device)
print("Train features:", train_features.shape)
print("Validation features:", val_features.shape)
print("Train ECG IDs:", [r["ecg_id"] for r in train_rows])
print("Validation ECG IDs:", [r["ecg_id"] for r in val_rows])
print("All features finite:",
      np.isfinite(train_features).all()
      and np.isfinite(val_features).all())

print("\nSUCCESS: Multi-sample ECG features extracted.")