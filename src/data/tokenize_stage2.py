import json
from pathlib import Path
from mlx_lm import load

MODEL_PATH = "/tmp/biomedgpt_mlx"
INPUT_DIR = Path("data/processed/stage2")
OUTPUT_DIR = Path("data/processed/stage2_tokenized")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

print("Loading BioMedGPT tokenizer...")
_, tokenizer = load(MODEL_PATH)

def encode(text):
    return tokenizer.encode(text, add_special_tokens=False)

for split in ("train", "val", "test"):
    source = INPUT_DIR / f"{split}.jsonl"
    destination = OUTPUT_DIR / f"{split}.jsonl"

    count = 0
    report_tokens = 0
    lead_tokens = 0

    with source.open() as fin, destination.open("w") as fout:
        for line in fin:
            row = json.loads(line)
            demo = row["demographics"]

            age = demo.get("age") or "unknown"
            gender = demo.get("gender") or "unknown"
            height = demo.get("height")
            weight = demo.get("weight")

            demographic_text = (
                f"This person is a {age}-year-old {gender}"
            )
            if height:
                demographic_text += f", height {height}"
            if weight:
                demographic_text += f", weight {weight}"
            demographic_text += ". The ECG signal is"

            report_prefix = " The ECG report indicates"
            general_prefix = " The anomalies in general:"
            lead_prefix = " lead "

            report_ids = encode(
                report_prefix + " " + row["report_target"] + "."
            )

            general_ids = encode(
                general_prefix + " " + row["general_context"] + "."
            )

            lead_sections = {}
            for lead in LEADS:
                lead_sections[lead] = encode(
                    lead_prefix + lead + ": " +
                    row["lead_targets"][lead] + "."
                )

            record = {
                "ecg_id": row["ecg_id"],
                "split": split,
                "embedding_index": row["embedding_index"],
                "demographic_ids": encode(demographic_text),
                "report_ids": report_ids,
                "general_ids": general_ids,
                "lead_ids": lead_sections,
            }

            fout.write(json.dumps(record) + "\n")

            count += 1
            report_tokens += len(report_ids)
            lead_tokens += sum(map(len, lead_sections.values()))

    print(
        f"{split}: {count} records | "
        f"report tokens={report_tokens:,} | "
        f"lead tokens={lead_tokens:,}"
    )

print("\nTokenization complete.")
print("Output:", OUTPUT_DIR)
