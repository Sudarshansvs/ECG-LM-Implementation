"""Extract 256-dimensional ECG embeddings using the trained ResNet encoder."""

from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.ecg_encoder import ECGResNet18


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "checkpoints/ecg_resnet18_weighted_best.pt"
DATA_DIR = ROOT / "data/processed/full"
OUTPUT_DIR = ROOT / "data/processed/ecg_embeddings"

BATCH_SIZE = 32
DEVICE = torch.device("cpu")


def load_model():
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    model = ECGResNet18(embedding_dim=256, num_classes=5)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print("Checkpoint loaded successfully.")
    return model


def extract_split(model, split):
    signals = np.load(DATA_DIR / f"X_{split}.npy")
    ecg_ids = np.load(DATA_DIR / f"ids_{split}.npy")

    assert len(signals) == len(ecg_ids)
    assert signals.shape[1:] == (12, 1000)

    dataset = TensorDataset(
        torch.tensor(signals, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    embeddings = []

    with torch.inference_mode():
        for batch in loader:
            x = batch[0].to(DEVICE)
            features = model.forward_features(x)
            embeddings.append(features.cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0)

    assert embeddings.shape == (len(ecg_ids), 256)
    assert np.isfinite(embeddings).all()

    np.save(OUTPUT_DIR / f"{split}_embeddings.npy", embeddings)
    np.save(OUTPUT_DIR / f"{split}_ids.npy", ecg_ids)

    print(
        f"{split}: embeddings={embeddings.shape}, "
        f"IDs={ecg_ids.shape}"
    )

    return embeddings, ecg_ids


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model()
    summary = {}

    for split in ["train", "val", "test"]:
        embeddings, ids = extract_split(model, split)

        summary[split] = {
            "records": int(len(ids)),
            "embedding_shape": list(embeddings.shape),
            "embedding_dimension": int(embeddings.shape[1]),
            "finite": bool(np.isfinite(embeddings).all())
        }

    summary["checkpoint"] = str(CHECKPOINT)

    with (OUTPUT_DIR / "metadata.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EXTRACTION COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
