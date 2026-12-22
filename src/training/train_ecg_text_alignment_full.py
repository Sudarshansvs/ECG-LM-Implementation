from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from src.models.ecg_text_alignment import ECGTextAlignmentModel
from src.training.contrastive_loss import multi_positive_contrastive_loss
from src.training.report_balanced_sampler import ReportBalancedBatchSampler


# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path("data/processed/full")
PAIR_DIR = ROOT / "text_pairs"
EMBED_DIR = ROOT / "text_embeddings"

CHECKPOINT_DIR = Path("checkpoints/full")
METRICS_DIR = Path("results/metrics/full")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 32
EPOCHS = 20
TEMPERATURE = 0.07

PROJECTION_LR = 5e-4
ENCODER_LR = 1e-5
WEIGHT_DECAY = 1e-4

DEVICE = torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# Dataset
# --------------------------------------------------

class ECGTextDataset(Dataset):

    def __init__(self, split):

        pair_path = PAIR_DIR / f"{split}_pairs.csv"
        signal_path = ROOT / f"X_{split}.npy"
        embedding_path = EMBED_DIR / f"{split}_text.npy"

        self.pairs = pd.read_csv(pair_path)

        self.signals = np.load(signal_path)
        self.text_embeddings = np.load(embedding_path)

        self.positions = self.pairs["position"].to_numpy(
            dtype=np.int64
        )

        reports = self.pairs["report"].fillna("").astype(str)

        if reports.str.strip().eq("").any():
            raise ValueError(
                f"Empty reports found in {split} pairs."
            )

        # Identical report strings receive the same ID
        self.report_ids, unique_reports = pd.factorize(reports)

        # Data integrity checks
        assert len(self.pairs) == len(self.text_embeddings)

        assert self.signals.ndim == 3
        assert self.signals.shape[1:] == (12, 1000)

        assert self.text_embeddings.shape[1] == 128

        assert self.positions.min() >= 0
        assert self.positions.max() < len(self.signals)

        assert np.isfinite(self.text_embeddings).all()

        print(f"\n{split.upper()} DATASET")
        print("Pairs:", len(self.pairs))
        print("Signals:", self.signals.shape)
        print("Text embeddings:", self.text_embeddings.shape)
        print("Unique reports:", len(unique_reports))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):

        position = self.positions[index]

        ecg = torch.from_numpy(
            self.signals[position].astype(
                np.float32,
                copy=False,
            )
        )

        text = torch.from_numpy(
            self.text_embeddings[index].astype(
                np.float32,
                copy=False,
            )
        )

        report_id = torch.tensor(
            self.report_ids[index],
            dtype=torch.long,
        )

        return ecg, text, report_id


# --------------------------------------------------
# Retrieval evaluation
# --------------------------------------------------

def retrieval_metrics(model, dataset):

    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )

    ecg_embeddings = []
    text_embeddings = []
    report_ids = []

    with torch.no_grad():

        for ecg, text, ids in loader:

            ecg = ecg.to(DEVICE)
            text = text.to(DEVICE)

            ecg_emb, text_emb = model(ecg, text)

            ecg_embeddings.append(ecg_emb.cpu())
            text_embeddings.append(text_emb.cpu())
            report_ids.append(ids)

    ecg_embeddings = torch.cat(ecg_embeddings)
    text_embeddings = torch.cat(text_embeddings)
    report_ids = torch.cat(report_ids)

    similarities = ecg_embeddings @ text_embeddings.T

    positive_mask = (
        report_ids[:, None] == report_ids[None, :]
    )

    def recall_at_k(scores, relevant, k):

        k = min(k, scores.shape[1])

        top_indices = scores.topk(
            k,
            dim=1,
        ).indices

        hits = relevant.gather(
            1,
            top_indices,
        ).any(dim=1)

        return hits.float().mean().item()

    # ECG -> text
    e2t_r1 = recall_at_k(similarities, positive_mask, 1)
    e2t_r5 = recall_at_k(similarities, positive_mask, 5)

    # Text -> ECG
    t2e_r1 = recall_at_k(similarities.T, positive_mask.T, 1)
    t2e_r5 = recall_at_k(similarities.T, positive_mask.T, 5)

    # ECG queries whose report appears only once
    counts = torch.bincount(report_ids)
    unique_query_mask = counts[report_ids] == 1

    if unique_query_mask.any():

        unique_r1 = recall_at_k(
            similarities[unique_query_mask],
            positive_mask[unique_query_mask],
            1,
        )

        unique_r5 = recall_at_k(
            similarities[unique_query_mask],
            positive_mask[unique_query_mask],
            5,
        )

    else:
        unique_r1 = float("nan")
        unique_r5 = float("nan")

    return {
        "ecg_to_text_r1": e2t_r1,
        "ecg_to_text_r5": e2t_r5,
        "text_to_ecg_r1": t2e_r1,
        "text_to_ecg_r5": t2e_r5,
        "unique_report_ecg_r1": unique_r1,
        "unique_report_ecg_r5": unique_r5,
        "mean_r1": (e2t_r1 + t2e_r1) / 2,
        "mean_r5": (e2t_r5 + t2e_r5) / 2,
    }


# --------------------------------------------------
# Main training
# --------------------------------------------------

def main():

    set_seed(SEED)

    torch.set_num_threads(4)

    print("=" * 60)
    print("FULL DATASET ECG-TEXT ALIGNMENT")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Temperature:", TEMPERATURE)

    # Load datasets
    train_dataset = ECGTextDataset("train")
    val_dataset = ECGTextDataset("val")

    # Report-balanced batches
    sampler = ReportBalancedBatchSampler(
        train_dataset.report_ids,
        batch_size=BATCH_SIZE,
        samples_per_report=2,
        seed=SEED,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=0,
    )

    print("\nTraining batches:", len(train_loader))

    # Load pretrained weighted ECG encoder
    model = ECGTextAlignmentModel(
        encoder_checkpoint=(
            Path("checkpoints")
            / "ecg_resnet18_weighted_best.pt"
        ),
        embedding_dim=128,
        unfreeze_layer4=True,
    ).to(DEVICE)

    encoder_parameters = [
        p for p in model.ecg_encoder.parameters()
        if p.requires_grad
    ]

    projection_parameters = (
        list(model.ecg_projection.parameters())
        + list(model.text_projection.parameters())
    )

    print(
        "\nTrainable encoder parameters:",
        sum(p.numel() for p in encoder_parameters),
    )

    print(
        "Trainable projection parameters:",
        sum(p.numel() for p in projection_parameters),
    )

    optimizer = AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": ENCODER_LR,
            },
            {
                "params": projection_parameters,
                "lr": PROJECTION_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    best_score = -1.0
    history = []

    best_checkpoint_path = (
        CHECKPOINT_DIR / "ecg_text_alignment_full_best.pt"
    )

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        # Keep encoder BatchNorm statistics fixed.
        model.ecg_encoder.eval()

        total_loss = 0.0

        progress = tqdm(
            train_loader,
            desc=f"Full Experiment B Epoch {epoch + 1}/{EPOCHS}",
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

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        train_loss = total_loss / len(train_loader)

        # Validation
        val_metrics = retrieval_metrics(
            model,
            val_dataset,
        )

        print(f"\nEpoch {epoch + 1}")
        print("Training loss:", round(train_loss, 5))
        print("Validation metrics:", val_metrics)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **val_metrics,
        })

        # Save best model based on validation mean Recall@1
        if val_metrics["mean_r1"] > best_score:

            best_score = val_metrics["mean_r1"]

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "seed": SEED,
                    "experiment": "full_dataset_report_balanced_layer4",
                    "batch_size": BATCH_SIZE,
                    "temperature": TEMPERATURE,
                    "encoder_lr": ENCODER_LR,
                    "projection_lr": PROJECTION_LR,
                },
                best_checkpoint_path,
            )

            print("Saved best full-dataset checkpoint.")

        # Save progress after every epoch
        pd.DataFrame(history).to_csv(
            METRICS_DIR / "ecg_text_alignment_full_history.csv",
            index=False,
        )

    print("\n" + "=" * 60)
    print("FULL DATASET EXPERIMENT B COMPLETED")
    print("=" * 60)

    print("Best validation mean Recall@1:", best_score)
    print("Checkpoint:", best_checkpoint_path)
    print(
        "Metrics:",
        METRICS_DIR / "ecg_text_alignment_full_history.csv",
    )


if __name__ == "__main__":
    main()
