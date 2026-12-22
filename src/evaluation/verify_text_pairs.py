from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/processed")
PAIR_DIR = ROOT / "text_pairs"

for split in ["train", "val", "test"]:
    pairs = pd.read_csv(PAIR_DIR / f"{split}_pairs.csv")
    signals = np.load(ROOT / f"X_{split}.npy")
    ids = np.load(ROOT / f"ids_{split}.npy")

    print(f"\n===== {split.upper()} =====")

    assert pairs["ecg_id"].is_unique
    assert pairs["position"].is_unique

    for _, row in pairs.iterrows():
        pos = int(row["position"])
        assert 0 <= pos < len(signals)
        assert int(ids[pos]) == int(row["ecg_id"])

    print("Pairs verified:", len(pairs))
    print("Signal shape:", signals.shape)
    print("Unique reports:", pairs["report"].nunique())
    print("Human-validated:",
          pairs["validated_by_human"].astype(bool).sum())
    print("Mean report characters:",
          round(pairs["report"].str.len().mean(), 2))

    print("\nSample ECG–text pairs:")
    for _, row in pairs.head(5).iterrows():
        print(
            f"ECG ID: {int(row['ecg_id'])} | "
            f"Position: {int(row['position'])}"
        )
        print("Report:", row["report"])
        print()

print("All ECG–text pair checks passed.")
