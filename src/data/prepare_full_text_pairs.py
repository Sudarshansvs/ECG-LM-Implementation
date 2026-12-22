from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("data/processed/full")
OUTPUT = ROOT / "text_pairs"
OUTPUT.mkdir(parents=True, exist_ok=True)

for split in ["train", "val", "test"]:

    ids = np.load(ROOT / f"ids_{split}.npy")
    reports = pd.read_csv(ROOT / f"{split}_reports.csv")

    assert len(ids) == len(reports)

    assert np.array_equal(
        ids,
        reports["ecg_id"].to_numpy()
    ), f"ECG ID mismatch in {split}"

    id_to_position = {
        int(ecg_id): position
        for position, ecg_id in enumerate(ids)
    }

    reports["report"] = (
        reports["report"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    pairs = reports[reports["report"] != ""].copy()

    pairs["position"] = pairs["ecg_id"].map(
        id_to_position
    )

    pairs.to_csv(
        OUTPUT / f"{split}_pairs.csv",
        index=False
    )

    print(f"\n{split.upper()}")
    print("Total ECGs:", len(ids))
    print("Valid text pairs:", len(pairs))
    print("Unique reports:", pairs["report"].nunique())
    print(
        "Human validated:",
        pairs["validated_by_human"].sum()
    )
    print(
        "Repeated report coverage:",
        pairs["report"].duplicated(keep=False).sum()
    )

print("\nFull ECG-text pair preparation completed.")
