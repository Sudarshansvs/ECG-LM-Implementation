"""
PTB-XL+ 12SL feature extractor.

Preserves original CSV values and dictionary metadata.
Does not apply unit conversion factors or execute dictionary expressions.
"""

import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterator, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FEATURES_PATH = (
    PROJECT_ROOT / "data/raw/ptb-xl-plus/features/12sl_features.csv"
)

DEFAULT_DICTIONARY_PATH = (
    PROJECT_ROOT / "data/raw/ptb-xl-plus/features/feature_description.csv"
)

LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)


def parse_value(raw_value: Optional[str]) -> Optional[Any]:
    """Convert a CSV numeric value while preserving missing values."""
    if raw_value is None or raw_value.strip() == "":
        return None

    try:
        value = float(raw_value)
    except (ValueError, TypeError):
        return raw_value

    if not math.isfinite(value):
        return None

    if value.is_integer():
        return int(value)

    return value


class PTBXLPlusFeatureExtractor:
    def __init__(
        self,
        features_path: Path = DEFAULT_FEATURES_PATH,
        dictionary_path: Path = DEFAULT_DICTIONARY_PATH,
    ):
        self.features_path = Path(features_path)
        self.dictionary_path = Path(dictionary_path)

        self.dictionary = self._load_dictionary()
        self.columns = self._load_columns()

        self.global_features = {}
        self.lead_features = {}
        self.unavailable_features = []

        self._build_feature_index()

    def _load_dictionary(self):
        with self.dictionary_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            rows = list(csv.DictReader(file))

        definitions = {}

        for row in rows:
            feature_id = (row.get("id") or "").strip()

            if not feature_id:
                continue

            if feature_id in definitions:
                raise ValueError(
                    f"Duplicate feature definition: {feature_id}"
                )

            definitions[feature_id] = {
                key: (value.strip() if isinstance(value, str) else value)
                for key, value in row.items()
            }

        return definitions

    def _load_columns(self):
        with self.features_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.DictReader(file)

            if not reader.fieldnames:
                raise ValueError("Feature CSV has no header.")

            if "ecg_id" not in reader.fieldnames:
                raise ValueError("Feature CSV is missing ecg_id.")

            return set(reader.fieldnames)

    def _build_feature_index(self):
        for feature_id, definition in self.dictionary.items():

            if feature_id.endswith("_X"):
                template = feature_id[:-1]

                available_leads = [
                    lead for lead in LEADS
                    if template + lead in self.columns
                ]

                if available_leads:
                    self.lead_features[feature_id] = {
                        "definition": definition,
                        "columns": {
                            lead: template + lead
                            for lead in available_leads
                        },
                    }
                else:
                    self.unavailable_features.append(feature_id)

            elif feature_id in self.columns:
                self.global_features[feature_id] = {
                    "definition": definition,
                    "column": feature_id,
                }

            else:
                # Some features may be dictionary expressions rather than
                # directly stored CSV columns. We do not calculate them here.
                self.unavailable_features.append(feature_id)

    @staticmethod
    def _feature_value(raw_value, definition, source_column):
        return {
            "value": parse_value(raw_value),
            "raw_value": raw_value,
            "unit": definition.get("unit") or None,
            "source_column": source_column,
            "12sl_mapping": definition.get("12sl_feature") or None,
            "12sl_conversion_factor": (
                definition.get("consistent_units_12sl") or None
            ),
            "unig_mapping": definition.get("unig_feature") or None,
            "unig_conversion_factor": (
                definition.get("consistent_units_unig") or None
            ),
        }

    def extract_row(self, row: Dict[str, str]) -> Dict[str, Any]:
        """Extract structured features from one CSV record."""

        result = {
            "ecg_id": row.get("ecg_id"),
            "global": {},
            "leads": {lead: {} for lead in LEADS},
        }

        for feature_id, item in self.global_features.items():
            column = item["column"]
            result["global"][feature_id] = self._feature_value(
                row.get(column),
                item["definition"],
                column,
            )

        for feature_id, item in self.lead_features.items():
            for lead, column in item["columns"].items():
                result["leads"][lead][feature_id] = self._feature_value(
                    row.get(column),
                    item["definition"],
                    column,
                )

        # Include explicitly named single-lead features, e.g. P_Term_V1.
        for feature_id, definition in self.dictionary.items():
            if feature_id in self.global_features:
                continue

            if feature_id in self.lead_features:
                continue

            for lead in LEADS:
                suffix = "_" + lead

                if feature_id.endswith(suffix) and feature_id in self.columns:
                    result["leads"][lead][feature_id] = (
                        self._feature_value(
                            row.get(feature_id),
                            definition,
                            feature_id,
                        )
                    )
                    break

        return result

    def get(self, ecg_id: str) -> Dict[str, Any]:
        """Extract one ECG record by ecg_id."""

        ecg_id = str(ecg_id)

        with self.features_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            for row in csv.DictReader(file):
                if row.get("ecg_id") == ecg_id:
                    return self.extract_row(row)

        raise KeyError(f"ECG ID not found: {ecg_id}")

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        """Stream all ECG records without loading the complete CSV."""

        with self.features_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as file:
            for row in csv.DictReader(file):
                yield self.extract_row(row)

    def summary(self) -> Dict[str, Any]:
        return {
            "csv_columns": len(self.columns),
            "dictionary_definitions": len(self.dictionary),
            "global_features_available": len(self.global_features),
            "lead_feature_templates_available": len(self.lead_features),
            "lead_columns_available": sum(
                len(item["columns"])
                for item in self.lead_features.values()
            ),
            "unavailable_dictionary_features": len(
                self.unavailable_features
            ),
            "leads": list(LEADS),
        }


if __name__ == "__main__":
    extractor = PTBXLPlusFeatureExtractor()

    print("=== EXTRACTOR SUMMARY ===")
    for key, value in extractor.summary().items():
        print(f"{key}: {value}")

    print("\n=== ECG ID 1 SAMPLE ===")
    sample = extractor.get("1")

    for feature in (
        "HR_Ventr_Global",
        "PR_Int_Global",
        "QT_Int_Global",
        "QRS_Dur_Global",
    ):
        print(
            feature,
            "=", sample["global"].get(feature, {}).get("value"),
        )

    print("\n=== LEAD I SAMPLE ===")
    for feature in ("P_Amp_X", "R_Amp_X", "T_Amp_X"):
        item = sample["leads"]["I"].get(feature)
        print(feature, "=", item["value"] if item else None)
