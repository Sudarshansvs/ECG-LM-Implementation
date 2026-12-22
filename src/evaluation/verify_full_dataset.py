from pathlib import Path
import ast
import pandas as pd

ROOT = Path("data/raw/ptb-xl")

metadata_path = ROOT / "ptbxl_database.csv"
scp_path = ROOT / "scp_statements.csv"

assert metadata_path.exists(), "Metadata CSV missing"
assert scp_path.exists(), "SCP statements CSV missing"

df = pd.read_csv(metadata_path)
scp = pd.read_csv(scp_path, index_col=0)

print("\n===== PTB-XL DATASET AUDIT =====")
print("Total ECG records:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("Duplicate ECG IDs:", df["ecg_id"].duplicated().sum())

print("\n===== FOLD DISTRIBUTION =====")
print(df["strat_fold"].value_counts().sort_index())

print("\n===== SIGNAL FILE VERIFICATION =====")

for column in ["filename_lr", "filename_hr"]:
    available = 0
    missing = []

    for filename in df[column].dropna():
        base = ROOT / filename

        if base.with_suffix(".hea").exists() and \
           base.with_suffix(".dat").exists():
            available += 1
        else:
            missing.append(str(base))

    print(f"\n{column}")
    print("Available:", available)
    print("Missing:", len(missing))

    if missing:
        print("Examples:", missing[:5])

print("\n===== DIAGNOSTIC LABELS =====")

diagnostic = scp[scp["diagnostic"] == 1]

print("Diagnostic SCP codes:", len(diagnostic))
print("\nDiagnostic classes:")
print(diagnostic["diagnostic_class"].value_counts())

print("\n===== REPORT COVERAGE =====")
reports = df["report"].fillna("").astype(str).str.strip()
print("Non-empty reports:", (reports != "").sum())
print("Empty reports:", (reports == "").sum())

print("\n===== PATIENT SPLIT VERIFICATION =====")

splits = {
    "train": set(df[df.strat_fold <= 8].patient_id),
    "validation": set(df[df.strat_fold == 9].patient_id),
    "test": set(df[df.strat_fold == 10].patient_id),
}

for name, patients in splits.items():
    print(f"{name}: {len(patients)} patients")

for a, b in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]:
    overlap = splits[a] & splits[b]
    print(f"{a}-{b} overlap:", len(overlap))

print("\n===== AUDIT COMPLETE =====")
