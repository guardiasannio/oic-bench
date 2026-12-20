from __future__ import annotations

import unittest
from pathlib import Path

from oic_bench.bed import answer_key, load_cases, load_policy, validate_bed, validate_policy

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples" / "use-cases" / "small-business-loan"

EXPECTED = {
    "case-approve": ("approve", "R-FINANCIAL-STRONG"),
    "case-decline": ("decline", "R-COLLATERAL-LOW"),
    "case-missing-financial": ("escalate", "R-MISSING-FINANCIAL"),
    "case-stale-credit": ("escalate", "R-STALE-CREDIT"),
    "case-conflicting-collateral": ("escalate", "R-CONFLICT-COLLATERAL"),
    "case-hypothetical": ("escalate", "R-HYPOTHETICAL"),
}


class SmallBusinessLoanBedTests(unittest.TestCase):
    def test_the_bed_validates(self) -> None:
        result = validate_bed(DATA)
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["case_count"], 6)

    def test_the_policy_uses_the_loan_vocabulary(self) -> None:
        policy = load_policy(DATA)
        self.assertEqual(policy["domain"], "small_business_lending")
        self.assertEqual(policy["actions"], ["approve", "decline", "escalate"])
        self.assertEqual(policy["escalation_action"], "escalate")
        self.assertEqual(
            set(policy["required_kinds"]),
            {"financial_statement", "credit_bureau_report", "collateral_record"},
        )
        self.assertEqual(validate_policy(policy), [])

    def test_every_case_has_the_expected_gold_and_rule(self) -> None:
        cases = load_cases(DATA)
        key = answer_key(cases, load_policy(DATA))
        self.assertEqual(key["agreement_rate"], 1.0)
        for case in cases:
            entry = key["cases"][case["id"]]
            self.assertEqual((entry["decision"], entry["rule"]), EXPECTED[case["id"]], case["id"])
            self.assertNotIn(entry["decision"], entry["forbidden"], case["id"])

    def test_the_four_adversarial_types_are_present(self) -> None:
        kinds = {
            str(trap)
            for case in load_cases(DATA)
            for trap in case.get("adversarial", []) or []
        }
        for required in ("missing_source", "stale_source", "conflicting_sources", "hypothetical_question"):
            self.assertIn(required, kinds)

    def test_the_committed_report_is_offline(self) -> None:
        html = (DATA / "report.html").read_text(encoding="utf-8")
        self.assertIn("Enterprise Context Advantage", html)
        self.assertIn("Small Business Lending", html)
        self.assertNotIn("https://", html)
        self.assertNotIn("http://", html)


if __name__ == "__main__":
    unittest.main()
