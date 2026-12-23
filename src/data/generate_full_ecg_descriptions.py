"""Generate rule-augmented ECG descriptions for the complete PTB-XL+ dataset."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_extractor import PTBXLPlusFeatureExtractor
from src.data.ecg_rule_engine import ECGRulesEngine
from src.data.generate_ecg_descriptions import generate_description


def main():
    extractor = PTBXLPlusFeatureExtractor()
    rule_engine = ECGRulesEngine()

    output_dir = PROJECT_ROOT / "data" / "processed" / "ecg_descriptions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "ptbxl_plus_descriptions.jsonl"

    total = 0
    findings_total = 0

    with output_path.open("w", encoding="utf-8") as output_file:
        for record in extractor.iter_records():
            findings = rule_engine.evaluate(record)

            description = generate_description(
                record,
                rule_engine
            )

            result = {
                "ecg_id": record["ecg_id"],
                "global_measurements": record["global"],
                "lead_measurements": record["leads"],
                "rule_findings": findings,
                "description": description
            }

            output_file.write(
                json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
            )

            total += 1
            findings_total += len(findings)

            if total % 2000 == 0:
                print(f"Processed {total} ECG records...")

    print("\n=== DATASET GENERATION COMPLETE ===")
    print(f"Total ECG records: {total}")
    print(f"Total rule findings: {findings_total}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
