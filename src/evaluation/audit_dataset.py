
import pandas as pd
import numpy as np

DATA = "data/raw/ptb-xl/"

df = pd.read_csv(DATA + "ptbxl_database.csv")
scp = pd.read_csv(DATA + "scp_statements.csv", index_col=0)

print("\nDATASET OVERVIEW")
print("Total records:", len(df))
print("Unique patients:", df["patient_id"].nunique())
print("Sampling frequencies:", df["filename_lr"].notna().sum())
print("Available folds:")
print(df["strat_fold"].value_counts().sort_index())

print("\nSCP STATEMENTS")
print("Diagnostic classes:")
print(
    scp.loc[
        scp["diagnostic"] == 1,
        "diagnostic_class"
    ].value_counts(dropna=False)
)

print("\nSPLIT PATIENT COUNTS")
for name, folds in {
    "train": list(range(1, 9)),
    "validation": [9],
    "test": [10],
}.items():
    subset = df[df["strat_fold"].isin(folds)]
    print(
        name,
        "records:", len(subset),
        "patients:", subset["patient_id"].nunique()
    )

print("\nPATIENT OVERLAP")
train = set(df[df.strat_fold.isin(range(1, 9))]["patient_id"])
val = set(df[df.strat_fold == 9]["patient_id"])
test = set(df[df.strat_fold == 10]["patient_id"])

print("Train-validation:", len(train & val))
print("Train-test:", len(train & test))
print("Validation-test:", len(val & test))

print("\nLABEL MAPPING CHECK")
print(scp.head(10))
