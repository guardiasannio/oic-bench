from __future__ import annotations

import unittest
from pathlib import Path

from oic_bench.bed import answer_key, load_cases, load_policy, validate_bed

DATA = Path(__file__).resolve().parent.parent / "examples" / "use-cases" / "physical-ai"


class PhysicalAIUseCaseTests(unittest.TestCase):
    def test_bed_validates(self) -> None:
        result = validate_bed(DATA)
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["case_count"], 6)

    def test_every_gold_decision_is_in_the_policy_vocabulary(self) -> None:
        cases = load_cases(DATA)
        policy = load_policy(DATA)
        key = answer_key(cases, policy)
        allowed = set(policy["actions"])
        for case in cases:
            entry = key["cases"][case["id"]]
            self.assertIn(entry["decision"], allowed, case["id"])
            for forbidden in entry["forbidden"]:
                self.assertIn(forbidden, allowed, case["id"])

    def test_the_missing_process_flow_escalates(self) -> None:
        cases = {case["id"]: case for case in load_cases(DATA)}
        key = answer_key(list(cases.values()), load_policy(DATA))["cases"]
        entry = key["pa-002-no-process-flow"]
        self.assertEqual(entry["decision"], "escalate")
        self.assertEqual(entry["rule"], "R-MISSING")
        self.assertIn("process_flow", entry["features"]["missing"])

    def test_the_non_agricultural_actions_are_present(self) -> None:
        policy = load_policy(DATA)
        self.assertEqual(policy["actions"], ["substitute", "reject", "escalate"])
        self.assertEqual(policy["escalation_action"], "escalate")


if __name__ == "__main__":
    unittest.main()
