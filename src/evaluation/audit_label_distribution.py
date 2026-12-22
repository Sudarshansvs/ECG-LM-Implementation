
import numpy as np

CLASSES = ["NORM", "CD", "MI", "STTC", "HYP"]

for split in ["train", "val", "test"]:
    y = np.load(f"data/processed/y_{split}.npy")

    print(f"\n{split.upper()} DISTRIBUTION")
    print("Records:", len(y))

    for i, name in enumerate(CLASSES):
        positives = int(y[:, i].sum())
        negatives = len(y) - positives
        prevalence = positives / len(y)

        print(
            f"{name:5s} | "
            f"positive={positives:5d} | "
            f"negative={negatives:5d} | "
            f"prevalence={prevalence:.3%}"
        )

    print("Total positive labels:", int(y.sum()))
    print("Average labels per ECG:", round(float(y.sum(axis=1).mean()), 3))
