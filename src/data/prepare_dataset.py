from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

from labels import (
    DIAGNOSTIC_CLASSES,
    encode_diagnostic_labels,
    load_diagnostic_code_mapping,
)

ROOT = Path("data/raw/ptb-xl")
OUTPUT = Path("data/processed")

OUTPUT.mkdir(parents=True, exist_ok=True)

METADATA = ROOT / "ptbxl_database.csv"
STATEMENTS = ROOT / "scp_statements.csv"

# Keep the first CPU experiment small.
TRAIN_LIMIT = 2000
VAL_LIMIT = 500

SEED = 42


def load_split(metadata, folds):
    return metadata[metadata["strat_fold"].isin(folds)].copy()


def prepare_split(df, mapping, split_name, limit=None):
    if limit is not None:
        df = df.sample(
            n=min(limit, len(df)),
            random_state=SEED
        )

    signals = []
    labels = []
    record_ids = []

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc=f"Preparing {split_name}"
    ):
        target = encode_diagnostic_labels(
            row["scp_codes"],
            mapping
        )

        # Skip recordings without any mapped diagnostic target.
        if sum(target) == 0:
            continue

        record_path = ROOT / row["filename_lr"]

        signal, fields = wfdb.rdsamp(str(record_path))

        if signal.shape != (1000, 12):
            raise ValueError(
                f"Unexpected waveform shape {signal.shape} "
                f"for ECG ID {row['ecg_id']}"
            )

        # Convert from [time, leads] to [leads, time].
        signal = signal.T.astype(np.float32)

        # Per-lead normalization for this initial baseline.
        mean = signal.mean(axis=1, keepdims=True)
        std = signal.std(axis=1, keepdims=True)
        signal = (signal - mean) / np.maximum(std, 1e-6)

        signals.append(signal)
        labels.append(target)
        record_ids.append(row["ecg_id"])

    X = np.stack(signals).astype(np.float32)
    y = np.asarray(labels, dtype=np.float32)

    np.save(OUTPUT / f"X_{split_name}.npy", X)
    np.save(OUTPUT / f"y_{split_name}.npy", y)
    np.save(
        OUTPUT / f"ids_{split_name}.npy",
        np.asarray(record_ids)
    )

    print(f"\n{split_name}:")
    print("Signals:", X.shape)
    print("Labels:", y.shape)
    print("Positive labels per class:", y.sum(axis=0))
    print("Saved processed arrays.")


def main():
    metadata = pd.read_csv(METADATA)
    mapping = load_diagnostic_code_mapping(STATEMENTS)

    train_df = load_split(metadata, list(range(1, 9)))
    val_df = load_split(metadata, [9])

    print("Training records available:", len(train_df))
    print("Validation records available:", len(val_df))

    prepare_split(
        train_df,
        mapping,
        "train",
        limit=TRAIN_LIMIT
    )

    prepare_split(
        val_df,
        mapping,
        "val",
        limit=VAL_LIMIT
    )


if __name__ == "__main__":
    main()
