from pathlib import Path
import pandas as pd
import numpy as np

PAIR_DIR = Path("data/processed/text_pairs")

for split in ["train", "val"]:
    df = pd.read_csv(PAIR_DIR / f"{split}_pairs.csv")

    counts = df["report"].value_counts()

    print(f"\n===== {split.upper()} DUPLICATE REPORT AUDIT =====")
    print("ECG–text pairs:", len(df))
    print("Unique reports:", len(counts))
    print("Reports appearing once:", int((counts == 1).sum()))
    print("Reports appearing multiple times:", int((counts > 1).sum()))
    print("Largest report group:", int(counts.max()))

    print("\nTop 10 report frequencies:")
    print(counts.head(10).to_string())

    print("\nECGs covered by repeated reports:",
          int(counts[counts > 1].sum()))

    print("Percentage covered by repeated reports:",
          round(counts[counts > 1].sum() / len(df) * 100, 2))
