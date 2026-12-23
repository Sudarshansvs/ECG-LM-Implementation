"""Generate factual ECG descriptions from PTB-XL+ measurements."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.feature_extractor import PTBXLPlusFeatureExtractor
from src.data.ecg_rule_engine import ECGRulesEngine


GLOBAL_FEATURES = [
    ("HR_Ventr_Global", "Ventricular heart rate"),
    ("HR_Atrial_Global", "Atrial heart rate"),
    ("PR_Int_Global", "PR interval"),
    ("QRS_Dur_Global", "QRS duration"),
    ("QT_Int_Global", "QT interval"),
    ("QT_IntBazett_Global", "Corrected QT interval (Bazett)"),
    ("P_AxisFront_Global", "P-wave frontal axis"),
    ("R_AxisFrontal_Global", "R-wave frontal axis"),
    ("T_AxisFront_Global", "T-wave frontal axis"),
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


def format_measurement(label, item):
    value = item["value"]

    if value is None:
        return None

    if isinstance(value, float):
        value_text = f"{value:.3f}".rstrip("0").rstrip(".")
        if value_text in ("-0", ""):
            value_text = "0"
    else:
        value_text = str(value)

    unit = item.get("unit")

    if unit == "mV*ms":
        unit = "mV·ms"

    unit_text = f" {unit}" if unit else ""

    return f"{label}: {value_text}{unit_text}"


def generate_description(record, rule_engine=None):
    sections = []
    global_lines = []

    for feature_id, label in GLOBAL_FEATURES:
        item = record["global"].get(feature_id)

        if item:
            line = format_measurement(label, item)
            if line:
                global_lines.append(line)

    if global_lines:
        sections.append(
            "General ECG measurements:\n"
            + "\n".join(global_lines)
        )

    for lead, features in record["leads"].items():
        lead_lines = []

        for feature_id, label in LEAD_FEATURES:
            item = features.get(feature_id)

            if item:
                line = format_measurement(label, item)
                if line:
                    lead_lines.append(line)

        if lead_lines:
            sections.append(
                f"Lead {lead}:\n" + "\n".join(lead_lines)
            )

    if rule_engine is not None:
        findings = rule_engine.evaluate(record)

        if findings:
            observation_lines = []

            for finding in findings:
                location = finding["location"]
                prefix = (
                    f"Lead {location}: "
                    if location != "global"
                    else ""
                )

                observation_lines.append(
                    f"{prefix}{finding['message']} "
                    f"Observed value: {finding['value']} "
                    f"{finding['unit']}."
                )

            sections.append(
                "Rule-based ECG observations:\n"
                + "\n".join(observation_lines)
            )
        else:
            sections.append(
                "Rule-based ECG observations:\n"
                "No enabled reference-range rules were triggered."
            )

    return "\n\n".join(sections)


def main():
    extractor = PTBXLPlusFeatureExtractor()
    rule_engine = ECGRulesEngine()

    record = extractor.get("1")
    description = generate_description(record, rule_engine)

    output_dir = Path("experiments/feature_descriptions")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "ecg_1_description.txt"
    output_path.write_text(description, encoding="utf-8")

    print("=== ECG DESCRIPTION ===")
    print(description)

    print(f"\nRule count: {len(rule_engine.rules)}")
    print(f"Triggered findings: {len(rule_engine.evaluate(record))}")
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
