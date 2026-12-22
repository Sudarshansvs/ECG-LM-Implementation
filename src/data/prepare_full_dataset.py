from pathlib import Path
import ast

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

from src.data.labels import (
    encode_diagnostic_labels,
    load_diagnostic_code_mapping,
)

ROOT = Path("data/raw/ptb-xl")
OUTPUT = Path("data/processed/full")
OUTPUT.mkdir(parents=True, exist_ok=True)

def main():
    metadata = pd.read_csv(ROOT / "ptbxl_database.csv")

    mapping = load_diagnostic_code_mapping(
        ROOT / "scp_statements.csv"
    )

    splits = {
        "train": list(range(1, 9)),
        "val": [9],
        "test": [10],
    }

    for split, folds in splits.items():

        df = metadata[
            metadata["strat_fold"].isin(folds)
        ].copy()

        signals = []
        labels = []
        ids = []
        reports = []

        print(f"\nPreparing {split}: {len(df)} records")

        for _, row in tqdm(
            df.iterrows(),
            total=len(df),
            desc=split
        ):
            target = encode_diagnostic_labels(
                row["scp_codes"],
                mapping
            )

            if sum(target) == 0:
                continue

            signal, _ = wfdb.rdsamp(
                str(ROOT / row["filename_lr"])
            )

            if signal.shape != (1000, 12):
                raise ValueError(
                    f"Unexpected shape: {signal.shape}"
                )

            signal = signal.T.astype(np.float32)

            mean = signal.mean(axis=1, keepdims=True)
            std = signal.std(axis=1, keepdims=True)

            signal = (
                signal - mean
            ) / np.maximum(std, 1e-6)

            signals.append(signal)
            labels.append(target)
            ids.append(int(row["ecg_id"]))

            reports.append({
                "ecg_id": int(row["ecg_id"]),
                "report": str(row["report"])
                if pd.notna(row["report"]) else "",
                "validated_by_human":
                    bool(row["validated_by_human"]),
                "strat_fold": int(row["strat_fold"]),
            })

        X = np.stack(signals).astype(np.float32)
        y = np.asarray(labels, dtype=np.float32)

        np.save(OUTPUT / f"X_{split}.npy", X)
        np.save(OUTPUT / f"y_{split}.npy", y)
        np.save(
            OUTPUT / f"ids_{split}.npy",
            np.asarray(ids)
        )

        pd.DataFrame(reports).to_csv(
            OUTPUT / f"{split}_reports.csv",
            index=False
        )

        print(f"\n{split.upper()} SUMMARY")
        print("Signals:", X.shape)
        print("Labels:", y.shape)
        print("Positive labels:", y.sum(axis=0))
        print("Non-empty reports:",
              sum(bool(r["report"].strip()) for r in reports))

    print("\nFull dataset preparation completed.")

if __name__ == "__main__":
    main()
