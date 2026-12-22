from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import wfdb

DATA_DIR = Path("data/raw/ptb-xl")
OUTPUT_DIR = Path("results/plots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

metadata = pd.read_csv(DATA_DIR / "ptbxl_database.csv")

# Find the first record whose waveform header exists.
selected = None

for _, row in metadata.iterrows():
    record_path = DATA_DIR / row["filename_lr"]

    if record_path.with_suffix(".hea").exists():
        selected = row
        break

if selected is None:
    raise FileNotFoundError(
        "No ECG waveform found. Check the PTB-XL download."
    )

record_path = DATA_DIR / selected["filename_lr"]

# Load waveform using WFDB.
record = wfdb.rdrecord(str(record_path))

signal = record.p_signal
sampling_rate = record.fs
lead_names = record.sig_name

print("ECG ID:", selected["ecg_id"])
print("Patient ID:", selected["patient_id"])
print("Sampling frequency:", sampling_rate, "Hz")
print("Signal shape:", signal.shape)
print("Number of leads:", len(lead_names))
print("Lead names:", lead_names)

assert signal.shape[1] == 12, "Expected 12 ECG leads"
assert sampling_rate == 100, "Expected 100 Hz recording"

duration = signal.shape[0] / sampling_rate
time = [i / sampling_rate for i in range(signal.shape[0])]

fig, axes = plt.subplots(
    12, 1,
    figsize=(15, 18),
    sharex=True
)

for i, ax in enumerate(axes):
    ax.plot(time, signal[:, i], linewidth=0.7)
    ax.set_ylabel(lead_names[i], rotation=0, labelpad=25)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    f"PTB-XL ECG Record {selected['ecg_id']} "
    f"({sampling_rate} Hz, {duration:.1f} seconds)",
    fontsize=14
)

plt.tight_layout()

output_path = OUTPUT_DIR / "ptbxl_sample_ecg.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")

print("\nSaved ECG visualization:", output_path)

plt.show()
