import math
import unittest

from src.data.feature_extractor import PTBXLPlusFeatureExtractor, LEADS


class TestPTBXLPlusFeatureExtractor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.extractor = PTBXLPlusFeatureExtractor()
        cls.sample = cls.extractor.get("1")

    def test_feature_inventory(self):
        summary = self.extractor.summary()

        self.assertEqual(summary["csv_columns"], 783)
        self.assertEqual(summary["global_features_available"], 26)
        self.assertEqual(summary["lead_feature_templates_available"], 63)
        self.assertEqual(summary["lead_columns_available"], 756)

    def test_all_twelve_leads_present(self):
        self.assertEqual(
            list(self.sample["leads"].keys()),
            list(LEADS),
        )

        for lead in LEADS:
            self.assertTrue(self.sample["leads"][lead])

    def test_known_global_values(self):
        expected = {
            "HR_Ventr_Global": 64,
            "PR_Int_Global": 154,
            "QT_Int_Global": 404,
            "QRS_Dur_Global": 80,
        }

        for feature, expected_value in expected.items():
            actual = self.sample["global"][feature]["value"]
            self.assertEqual(actual, expected_value)

    def test_known_lead_values(self):
        expected = {
            "P_Amp_X": 0.102,
            "R_Amp_X": 0.629,
            "T_Amp_X": 0.18,
        }

        for feature, expected_value in expected.items():
            actual = self.sample["leads"]["I"][feature]["value"]
            self.assertAlmostEqual(actual, expected_value, places=6)

    def test_units_are_preserved(self):
        p_amp = self.sample["leads"]["I"]["P_Amp_X"]
        self.assertEqual(p_amp["unit"], "mV")

        qrs_duration = self.sample["global"]["QRS_Dur_Global"]
        self.assertEqual(qrs_duration["unit"], "ms")

    def test_conversion_factors_are_metadata_only(self):
        p_amp = self.sample["leads"]["I"]["P_Amp_X"]

        self.assertAlmostEqual(p_amp["value"], 0.102, places=6)
        self.assertEqual(p_amp["12sl_conversion_factor"], "0.001")

    def test_missing_values_remain_none(self):
        from src.data.feature_extractor import parse_value

        self.assertIsNone(parse_value(""))
        self.assertIsNone(parse_value(None))
        self.assertIsNone(parse_value("nan"))
        self.assertIsNone(parse_value("inf"))

    def test_unknown_ecg_id_raises_error(self):
        with self.assertRaises(KeyError):
            self.extractor.get("NON_EXISTENT_ECG_ID")


if __name__ == "__main__":
    unittest.main()
