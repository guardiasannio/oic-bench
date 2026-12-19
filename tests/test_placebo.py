from __future__ import annotations

import unittest
from pathlib import Path

from oic_bench.bed import build_features, load_cases, load_policy
from oic_bench.runner import _placebo_case, _shift_records

DATA = Path(__file__).resolve().parent.parent / "data"


class PlaceboTests(unittest.TestCase):
    def test_the_placebo_view_does_not_keep_the_target_missing_finding(self) -> None:
        cases = {case["id"]: case for case in load_cases(DATA)}
        policy = load_policy(DATA)
        target = cases["case_missing_soil_moisture"]
        source = cases["case_clean_dry"]
        target_features = build_features(target, policy)
        self.assertIn("soil_moisture", target_features["missing"])

        shifted = _shift_records(target, source)
        placebo = _placebo_case(target, shifted)
        placebo_features = build_features(placebo, policy)
        self.assertNotIn("soil_moisture", placebo_features["missing"])
        self.assertNotEqual(placebo["records"], target["records"])

    def test_the_placebo_keeps_the_target_identity_and_time(self) -> None:
        cases = {case["id"]: case for case in load_cases(DATA)}
        target = cases["case_missing_soil_moisture"]
        source = cases["case_clean_dry"]
        placebo = _placebo_case(target, _shift_records(target, source))
        self.assertEqual(placebo["id"], target["id"])
        self.assertEqual(placebo["decision_at"], target["decision_at"])
        self.assertEqual(placebo["question"], target["question"])


if __name__ == "__main__":
    unittest.main()
