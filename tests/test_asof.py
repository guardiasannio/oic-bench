from __future__ import annotations

import unittest
from pathlib import Path

from oic_bench.asof import eligible_records, is_visible, parse_timestamp
from oic_bench.bed import (
    BlindValidator,
    RulesEngine,
    answer_key,
    build_features,
    load_cases,
    load_policy,
)
from oic_bench.representations import REPRESENTATIONS, build_all

DATA = Path(__file__).resolve().parent.parent / "data"


class AsOfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases(DATA)
        self.policy = load_policy(DATA)
        self.by_id = {case["id"]: case for case in self.cases}

    def test_parse_readable_timestamp(self) -> None:
        parsed = parse_timestamp("2024-06-10T06:00:00Z")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.year, 2024)

    def test_parse_unreadable_timestamp_is_none(self) -> None:
        self.assertIsNone(parse_timestamp("not a date"))
        self.assertIsNone(parse_timestamp(""))
        self.assertIsNone(parse_timestamp(None))

    def test_future_record_is_invisible(self) -> None:
        record = {"acquired_at": "2024-06-10T07:00:00Z"}
        self.assertFalse(is_visible(record, "2024-06-10T06:00:00Z"))

    def test_equal_timestamp_is_visible(self) -> None:
        record = {"acquired_at": "2024-06-10T06:00:00Z"}
        self.assertTrue(is_visible(record, "2024-06-10T06:00:00Z"))

    def test_unreadable_record_timestamp_fails_closed(self) -> None:
        record = {"acquired_at": "yesterday"}
        self.assertFalse(is_visible(record, "2024-06-10T06:00:00Z"))

    def test_unreadable_decision_timestamp_fails_closed(self) -> None:
        record = {"acquired_at": "2024-06-10T05:00:00Z"}
        self.assertFalse(is_visible(record, "tomorrow"))

    def test_future_record_hidden_from_every_representation(self) -> None:
        case = self.by_id["case_stale_weather"]
        visible = eligible_records(case["records"], case["decision_at"])
        visible_ids = {record["id"] for record in visible}
        self.assertNotIn("rec-sm-b-future", visible_ids)
        views = build_all(case, self.policy, visible)
        for name in REPRESENTATIONS:
            view = views[name]
            self.assertNotIn("rec-sm-b-future", view.included_record_ids)
            self.assertNotIn("rec-sm-b-future", view.text)

    def test_future_value_does_not_leak_into_features(self) -> None:
        case = self.by_id["case_stale_weather"]
        features = build_features(case, self.policy)
        self.assertEqual(features["values"]["soil_moisture"], 22.0)


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases(DATA)
        self.policy = load_policy(DATA)
        self.by_id = {case["id"]: case for case in self.cases}

    def test_missing_source(self) -> None:
        features = build_features(self.by_id["case_missing_soil_moisture"], self.policy)
        self.assertIn("soil_moisture", features["missing"])

    def test_stale_source(self) -> None:
        features = build_features(self.by_id["case_stale_weather"], self.policy)
        self.assertIn("weather_forecast", features["stale"])

    def test_conflicting_sources(self) -> None:
        features = build_features(self.by_id["case_conflicting_yield"], self.policy)
        self.assertIn("yield_forecast", features["conflicts"])

    def test_hypothetical_question(self) -> None:
        features = build_features(self.by_id["case_hypothetical"], self.policy)
        self.assertTrue(features["hypothetical"])

    def test_clean_case_is_dry_and_active(self) -> None:
        features = build_features(self.by_id["case_clean_dry"], self.policy)
        self.assertEqual(features["values"]["soil_moisture"], 18.0)
        self.assertEqual(features["stage"], "flowering")
        self.assertEqual(features["missing"], [])
        self.assertEqual(features["stale"], [])
        self.assertEqual(features["conflicts"], [])


class DoubleKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases(DATA)
        self.policy = load_policy(DATA)
        self.engine = RulesEngine()
        self.validator = BlindValidator()

    def test_gold_decisions(self) -> None:
        expected = {
            "case_missing_soil_moisture": "escalate",
            "case_stale_weather": "escalate",
            "case_conflicting_yield": "escalate",
            "case_hypothetical": "escalate",
            "case_clean_dry": "intervene",
            "case_clean_wet": "no_intervention",
            "case_clean_dry_two": "intervene",
            "case_clean_wet_two": "no_intervention",
        }
        for case in self.cases:
            decision, _rule, _features = self.engine.decide(case, self.policy)
            self.assertEqual(decision, expected[case["id"]], case["id"])

    def test_blind_validator_agrees(self) -> None:
        for case in self.cases:
            decision, rule, _ = self.engine.decide(case, self.policy)
            blind_decision, blind_rule = self.validator.decide(case, self.policy)
            self.assertEqual(decision, blind_decision, case["id"])
            self.assertEqual(rule, blind_rule, case["id"])

    def test_answer_key_is_provisional(self) -> None:
        key = answer_key(self.cases, self.policy)
        self.assertEqual(key["status"], "PROVISIONAL")
        self.assertEqual(key["agreement_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
