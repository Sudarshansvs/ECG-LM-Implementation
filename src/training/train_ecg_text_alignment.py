from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from src.models.ecg_text_alignment import ECGTextAlignmentModel
from src.training.contrastive_loss import (
    multi_positive_contrastive_loss,
)


ROOT = Path("data/processed")
PAIR_DIR = ROOT / "text_pairs"
EMBED_DIR = ROOT / "text_embeddings"

CHECKPOINT_DIR = Path("checkpoints")
METRICS_DIR = Path("results/metrics")

CHECKPOINT_DIR.mkdir(exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-3
TEMPERATURE = 0.07

DEVICE = torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ECGTextDataset(Dataset):
    def __init__(self, split):
        self.pairs = pd.read_csv(
            PAIR_DIR / f"{split}_pairs.csv"
        )

        self.signals = np.load(ROOT / f"X_{split}.npy")
        self.text_embeddings = np.load(
            EMBED_DIR / f"{split}_text.npy"
        )

        self.positions = self.pairs["position"].to_numpy(
            dtype=np.int64
        )

        self.report_ids, _ = pd.factorize(
            self.pairs["report"].fillna("").astype(str)
        )

        assert len(self.pairs) == len(self.text_embeddings)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        position = self.positions[index]

        ecg = torch.tensor(
            self.signals[position],
            dtype=torch.float32,
        )

        text = torch.tensor(
            self.text_embeddings[index],
            dtype=torch.float32,
        )

        report_id = torch.tensor(
            self.report_ids[index],
            dtype=torch.long,
        )

        return ecg, text, report_id


def retrieval_metrics(model, dataset):
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
    )

    ecg_embeddings = []
    text_embeddings = []
    report_ids = []

    with torch.no_grad():
        for ecg, text, ids in loader:
            ecg_emb, text_emb = model(ecg, text)

            ecg_embeddings.append(ecg_emb)
            text_embeddings.append(text_emb)
            report_ids.append(ids)

    ecg_embeddings = torch.cat(ecg_embeddings)
    text_embeddings = torch.cat(text_embeddings)
    report_ids = torch.cat(report_ids)

    similarities = ecg_embeddings @ text_embeddings.T

    positive_mask = (
        report_ids[:, None] == report_ids[None, :]
    )

    def recall_at_k(scores, relevant, k):
        top_indices = scores.topk(
            k, dim=1
        ).indices

        hits = relevant.gather(1, top_indices).any(dim=1)

        return hits.float().mean().item()

    # ECG -> report
    e2t_r1 = recall_at_k(similarities, positive_mask, 1)
    e2t_r5 = recall_at_k(similarities, positive_mask, 5)

    # Report -> ECG
    t2e_r1 = recall_at_k(similarities.T, positive_mask.T, 1)
    t2e_r5 = recall_at_k(similarities.T, positive_mask.T, 5)

    return {
        "ecg_to_text_r1": e2t_r1,
        "ecg_to_text_r5": e2t_r5,
        "text_to_ecg_r1": t2e_r1,
        "text_to_ecg_r5": t2e_r5,
        "mean_r1": (e2t_r1 + t2e_r1) / 2,
        "mean_r5": (e2t_r5 + t2e_r5) / 2,
    }


def main():
    set_seed(SEED)

    print("Loading datasets...")

    train_dataset = ECGTextDataset("train")
    val_dataset = ECGTextDataset("val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    print("Train pairs:", len(train_dataset))
    print("Validation pairs:", len(val_dataset))

    model = ECGTextAlignmentModel(
        encoder_checkpoint=(
            CHECKPOINT_DIR / "ecg_resnet18_weighted_best.pt"
        )
    ).to(DEVICE)

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters),
    )

    optimizer = AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_score = -1.0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        model.ecg_encoder.eval()

        total_loss = 0.0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}",
        )

        for ecg, text, report_ids in progress:
            ecg = ecg.to(DEVICE)
            text = text.to(DEVICE)
            report_ids = report_ids.to(DEVICE)

            optimizer.zero_grad()

            ecg_emb, text_emb = model(ecg, text)

            loss = multi_positive_contrastive_loss(
                ecg_emb,
                text_emb,
                report_ids,
                temperature=TEMPERATURE,
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / len(train_loader)

        val_metrics = retrieval_metrics(model, val_dataset)

        print(f"\nEpoch {epoch + 1}")
        print("Train loss:", round(train_loss, 4))
        print("Validation:", val_metrics)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **val_metrics,
        })

        if val_metrics["mean_r1"] > best_score:
            best_score = val_metrics["mean_r1"]

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "seed": SEED,
                },
                CHECKPOINT_DIR / "ecg_text_alignment_best.pt",
            )

            print("Saved best alignment checkpoint.")

    pd.DataFrame(history).to_csv(
        METRICS_DIR / "ecg_text_alignment_history.csv",
        index=False,
    )

    print("\nTraining completed.")
    print("Best validation mean Recall@1:", best_score)


if __name__ == "__main__":
    main()
