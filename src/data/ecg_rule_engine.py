"""Source-traceable ECG reference-range rule engine."""

import json
from pathlib import Path


RULES_PATH = Path(__file__).with_name("ecg_reference_ranges.json")


class ECGRulesEngine:
    def __init__(self, rules_path=RULES_PATH):
        with Path(rules_path).open(encoding="utf-8") as file:
            registry = json.load(file)

        self.rules = [
            rule for rule in registry["rules"]
            if rule["status"] == "enabled"
        ]

    @staticmethod
    def _number(item):
        if not item:
            return None
        value = item.get("value")
        return value if isinstance(value, (int, float)) else None

    def evaluate(self, record):
        findings = []

        for rule in self.rules:
            feature = rule["feature"]
            scope = rule["scope"]

            if scope == "global":
                value = self._number(record["global"].get(feature))
                locations = [("global", value)]

            else:
                locations = [
                    (lead, self._number(features.get(feature)))
                    for lead, features in record["leads"].items()
                ]

            for location, value in locations:
                if value is None:
                    continue

                message = None

                if "normal_min" in rule and value < rule["normal_min"]:
                    message = rule["below_message"]

                elif "normal_max_exclusive" in rule:
                    if value >= rule["normal_max_exclusive"]:
                        message = rule["above_message"]

                elif "normal_max" in rule and value > rule["normal_max"]:
                    message = rule["above_message"]

                if message:
                    findings.append({
                        "rule_id": rule["id"],
                        "feature": feature,
                        "location": location,
                        "value": value,
                        "unit": rule["unit"],
                        "message": message,
                        "source": rule["source"],
                    })

        return findings

    def describe(self, record):
        findings = self.evaluate(record)

        if not findings:
            return "No enabled reference-range rule was triggered."

        lines = []

        for finding in findings:
            location = finding["location"]
            prefix = (
                f"Lead {location}: "
                if location != "global"
                else ""
            )
            lines.append(
                f"{prefix}{finding['message']} "
                f"Observed value: {finding['value']} "
                f"{finding['unit']}."
            )

        return "\n".join(lines)
