import json
import numpy as np
from pathlib import Path

TEMPLATE_PATH = Path("data/processed/ecg_descriptions/ecg_lm_templates.jsonl")
EMBEDDING_DIR = Path("data/processed/ecg_embeddings")
OUTPUT_DIR = Path("data/processed/stage2")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load templates, indexed by ECG ID.
templates = {}
with TEMPLATE_PATH.open() as f:
    for line in f:
        row = json.loads(line)
        ecg_id = str(row["ecg_id"])
        if ecg_id in templates:
            raise ValueError(f"Duplicate template ECG ID: {ecg_id}")
        templates[ecg_id] = row

total_written = 0

for split in ("train", "val", "test"):
    ids = np.load(EMBEDDING_DIR / f"{split}_ids.npy", allow_pickle=True)
    embeddings = np.load(EMBEDDING_DIR / f"{split}_embeddings.npy")

    ids = [str(x) for x in ids]
    if len(ids) != len(embeddings):
        raise ValueError(f"{split}: embedding/ID count mismatch")

    if len(set(ids)) != len(ids):
        raise ValueError(f"{split}: duplicate ECG IDs")

    output_path = OUTPUT_DIR / f"{split}.jsonl"
    written = 0

    with output_path.open("w") as out:
        for embedding_index, ecg_id in enumerate(ids):
            if ecg_id not in templates:
                raise ValueError(f"Missing template for ECG ID {ecg_id}")

            row = templates[ecg_id]
            report = row.get("report_original")

            if not isinstance(report, str) or not report.strip():
                raise ValueError(f"Missing report for ECG ID {ecg_id}")

            lead_descriptions = row.get("lead_descriptions", {})
            if len(lead_descriptions) != 12:
                raise ValueError(f"Expected 12 lead descriptions for ECG ID {ecg_id}")

            record = {
                "ecg_id": ecg_id,
                "split": split,
                "embedding_index": embedding_index,
                "demographics": {
                    "age": row.get("age"),
                    "gender": row.get("gender"),
                    "height": row.get("height"),
                    "weight": row.get("weight"),
                },
                "general_context": row.get("general_description", ""),
                "report_target": report.strip(),
                "lead_targets": lead_descriptions,
            }

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    total_written += written
    print(f"{split}: wrote {written} records -> {output_path}")

print(f"\nTotal records written: {total_written}")
print("Stage 2 manifest creation complete.")
