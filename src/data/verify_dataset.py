from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/ptb-xl")

metadata_path = DATA_DIR / "ptbxl_database.csv"
statements_path = DATA_DIR / "scp_statements.csv"

assert metadata_path.exists(), "Missing ptbxl_database.csv"
assert statements_path.exists(), "Missing scp_statements.csv"

df = pd.read_csv(metadata_path)
scp = pd.read_csv(statements_path, index_col=0)

print("\n===== PTB-XL DATASET VERIFICATION =====")
print("Total records:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("Metadata columns:", len(df.columns))
print("Diagnostic statement rows:", len(scp))

print("\nFirst 5 records:")
print(df[["ecg_id", "patient_id", "filename_lr", "strat_fold"]].head())

print("\nPatient-level split folds:")
print(df["strat_fold"].value_counts().sort_index())

print("\nMissing values in important columns:")
print(
    df[["ecg_id", "patient_id", "filename_lr", "strat_fold"]]
    .isnull()
    .sum()
)

print("\nSample diagnostic labels:")
print(df["scp_codes"].head())

# Verify that all records have a corresponding 100 Hz waveform.
missing = []
for relative_path in df["filename_lr"].dropna():
    record_path = DATA_DIR / relative_path
    if not record_path.with_suffix(".hea").exists():
        missing.append(str(record_path))

print("\nMissing 100 Hz header files:", len(missing))
if missing:
    print("First missing files:", missing[:10])
else:
    print("All referenced 100 Hz headers exist.")

print("\n===== VERIFICATION COMPLETE =====")
