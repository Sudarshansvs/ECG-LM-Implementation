from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

from labels import (
    encode_diagnostic_labels,
    load_diagnostic_code_mapping,
)

ROOT = Path("data/raw/ptb-xl")
OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)


def main():
    metadata = pd.read_csv(ROOT / "ptbxl_database.csv")
    mapping = load_diagnostic_code_mapping(
        ROOT / "scp_statements.csv"
    )

    # Fold 10 is reserved for final testing.
    test_df = metadata[metadata["strat_fold"] == 10].copy()

    signals = []
    labels = []
    record_ids = []

    for _, row in tqdm(
        test_df.iterrows(),
        total=len(test_df),
        desc="Preparing test fold"
    ):
        target = encode_diagnostic_labels(
            row["scp_codes"], mapping
        )

        if sum(target) == 0:
            continue

        record_path = ROOT / row["filename_lr"]
        signal, fields = wfdb.rdsamp(str(record_path))

        if signal.shape != (1000, 12):
            raise ValueError(
                f"Unexpected shape {signal.shape} "
                f"for ECG {row['ecg_id']}"
            )

        signal = signal.T.astype(np.float32)

        # Must match the training preprocessing.
        mean = signal.mean(axis=1, keepdims=True)
        std = signal.std(axis=1, keepdims=True)
        signal = (signal - mean) / np.maximum(std, 1e-6)

        signals.append(signal)
        labels.append(target)
        record_ids.append(row["ecg_id"])

    X = np.stack(signals).astype(np.float32)
    y = np.asarray(labels, dtype=np.float32)

    np.save(OUTPUT / "X_test.npy", X)
    np.save(OUTPUT / "y_test.npy", y)
    np.save(OUTPUT / "ids_test.npy", np.asarray(record_ids))

    print("Test signals:", X.shape)
    print("Test labels:", y.shape)
    print("Positive labels:", y.sum(axis=0))
    print("Saved test fold.")


if __name__ == "__main__":
    main()
