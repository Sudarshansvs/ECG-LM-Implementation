import ast
from pathlib import Path

import pandas as pd

DIAGNOSTIC_CLASSES = ["NORM", "CD", "MI", "STTC", "HYP"]


def load_diagnostic_code_mapping(statements_path):
    """
    Map individual SCP codes to their diagnostic superclass.
    Only diagnostic SCP codes are retained.
    """
    statements = pd.read_csv(statements_path, index_col=0)

    required = {"diagnostic", "diagnostic_class"}
    missing = required - set(statements.columns)

    if missing:
        raise ValueError(f"Missing columns in SCP statements: {missing}")

    mapping = {}

    for code, row in statements.iterrows():
        if row["diagnostic"] == 1:
            superclass = row["diagnostic_class"]

            if superclass in DIAGNOSTIC_CLASSES:
                mapping[str(code)] = superclass

    return mapping


def encode_diagnostic_labels(scp_codes, code_mapping):
    """
    Convert a PTB-XL scp_codes dictionary into a multi-hot vector.
    """
    if isinstance(scp_codes, str):
        scp_codes = ast.literal_eval(scp_codes)

    target = [0.0] * len(DIAGNOSTIC_CLASSES)

    for code in scp_codes:
        superclass = code_mapping.get(str(code))

        if superclass:
            index = DIAGNOSTIC_CLASSES.index(superclass)
            target[index] = 1.0

    return target


if __name__ == "__main__":
    root = Path("data/raw/ptb-xl")

    mapping = load_diagnostic_code_mapping(
        root / "scp_statements.csv"
    )

    print("Diagnostic classes:", DIAGNOSTIC_CLASSES)
    print("Mapped diagnostic SCP codes:", len(mapping))
    print("Sample mappings:", list(mapping.items())[:10])
