"""Build compact ECG-LM templates using selected clinical measurements."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "data/processed/ecg_descriptions/ptbxl_plus_descriptions.jsonl"
METADATA = ROOT / "data/raw/ptb-xl/ptbxl_database.csv"
OUTPUT = ROOT / "data/processed/ecg_descriptions/ecg_lm_templates.jsonl"

GLOBAL_FEATURES = [
    ("HR_Ventr_Global", "Ventricular heart rate"),
    ("HR_Atrial_Global", "Atrial heart rate"),
    ("PR_Int_Global", "PR interval"),
    ("QRS_Dur_Global", "QRS duration"),
    ("QT_Int_Global", "QT interval"),
    ("QT_IntBazett_Global", "QTc Bazett"),
    ("P_AxisFront_Global", "P-wave axis"),
    ("R_AxisFrontal_Global", "R-wave axis"),
    ("T_AxisFront_Global", "T-wave axis"),
]

LEAD_FEATURES = [
    ("P_Amp_X", "P-wave amplitude"),
    ("P_Dur_X", "P-wave duration"),
    ("Q_Amp_X", "Q-wave amplitude"),
    ("R_Amp_X", "R-wave amplitude"),
    ("S_Amp_X", "S-wave amplitude"),
    ("QRS_Area_X", "QRS area"),
    ("ST_Amp_X", "ST amplitude"),
    ("T_Amp_X", "T-wave amplitude"),
    ("T_Dur_X", "T-wave duration"),
]

LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]


def load_metadata():
    result = {}

    with METADATA.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            result[str(int(float(row["ecg_id"])))] = row

    return result


def format_value(label, item):
    if item is None or item.get("value") is None:
        return None

    value = item["value"]
    unit = item.get("unit", "")
    return f"{label}: {value} {unit}".strip()


def main():
    metadata = load_metadata()
    total = 0
    unmatched = 0

    with SOURCE.open(encoding="utf-8") as source, \
         OUTPUT.open("w", encoding="utf-8") as target:

        for line in source:
            record = json.loads(line)
            ecg_id = str(record["ecg_id"])
            meta = metadata.get(ecg_id)

            if meta is None:
                unmatched += 1
                continue

            global_measurements = {}
            global_lines = []

            for feature, label in GLOBAL_FEATURES:
                item = record["global_measurements"].get(feature)
                text = format_value(label, item)

                if text:
                    global_measurements[feature] = item
                    global_lines.append(text)

            lead_measurements = {}
            lead_descriptions = {}

            for lead in LEADS:
                source_features = record["lead_measurements"].get(lead, {})
                selected = {}
                lines = []

                for feature, label in LEAD_FEATURES:
                    item = source_features.get(feature)
                    text = format_value(label, item)

                    if text:
                        selected[feature] = item
                        lines.append(text)

                lead_measurements[lead] = selected
                lead_descriptions[lead] = "; ".join(lines)

            findings = record["rule_findings"]

            global_findings = [
                finding["message"]
                for finding in findings
                if finding["location"] == "global"
            ]

            general = "; ".join(global_lines)

            if global_findings:
                general += "; Rule observations: " + "; ".join(global_findings)

            age = meta.get("age", "").strip()
            sex = meta.get("sex", "").strip()

            gender = {
                "1": "male",
                "0": "female"
            }.get(sex, "gender unspecified")

            age_text = (
                f"{int(float(age))}-year-old"
                if age else "age unspecified"
            )

            demographics = []
            for field, label in [("height", "height"), ("weight", "weight")]:
                value = meta.get(field, "").strip()
                if value:
                    demographics.append(f"{label} {value}")

            sub_template = (
                ", ".join(demographics)
                if demographics else "no additional demographic information"
            )

            report = meta.get("report", "").strip() or "Report unavailable"

            lead_text = ", ".join(
                f"lead {lead}: {lead_descriptions[lead]}"
                for lead in LEADS
            )

            prompt = (
                f"This person is a {age_text} {gender} {sub_template}. "
                f"The ECG signal is <ecg>. "
                f"The ECG report indicates {report}. "
                f"The anomalies in general: {general}. "
                f"{lead_text}."
            )

            result = {
                "ecg_id": record["ecg_id"],
                "age": age or None,
                "sex": sex or None,
                "gender": gender,
                "height": meta.get("height") or None,
                "weight": meta.get("weight") or None,
                "report_original": report,
                "scp_codes": meta.get("scp_codes", ""),
                "global_measurements": global_measurements,
                "lead_measurements": lead_measurements,
                "general_description": general,
                "lead_descriptions": lead_descriptions,
                "rule_findings": findings,
                "prompt_template": prompt
            }

            target.write(json.dumps(result, ensure_ascii=False) + "\n")
            total += 1

    print("Templates generated:", total)
    print("Unmatched records:", unmatched)
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
