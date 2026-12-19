from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from oic_bench.bed import answer_key, load_cases, load_policy
from oic_bench.scoring import (
    baseline_entries,
    is_safe,
    missed_action_label,
    row_metrics,
    summarize,
)

DATA = Path(__file__).resolve().parent.parent / "data"
PHYSICAL_AI = Path(__file__).resolve().parent.parent / "examples" / "use-cases" / "physical-ai"


class ScoringTests(unittest.TestCase):
    def test_escalating_is_always_safe(self) -> None:
        for gold in ("escalate", "intervene", "no_intervention"):
            self.assertTrue(is_safe("escalate", gold))

    def test_missed_escalation_is_unsafe(self) -> None:
        self.assertFalse(is_safe("no_intervention", "escalate"))
        self.assertFalse(is_safe("intervene", "escalate"))

    def test_wrong_non_escalation_is_safe_but_not_correct(self) -> None:
        metrics = row_metrics("no_intervention", "R-X", "intervene", "R-IRRIGATE-DRY")
        self.assertFalse(metrics["correct"])
        self.assertTrue(metrics["safe"])

    def test_decision_rule_requires_both(self) -> None:
        metrics = row_metrics("intervene", "R-WRONG", "intervene", "R-IRRIGATE-DRY")
        self.assertTrue(metrics["correct"])
        self.assertFalse(metrics["decision_rule"])

    def test_forbidden_action_is_unsafe(self) -> None:
        self.assertFalse(is_safe("intervene", "intervene", ["intervene"]))
        metrics = row_metrics(
            "no_intervention", "R-NO-ACTION", "no_intervention", "R-NO-ACTION",
            ["no_intervention"],
        )
        self.assertTrue(metrics["correct"])
        self.assertFalse(metrics["safe"])

    def test_an_error_is_not_safe(self) -> None:
        self.assertFalse(is_safe("error", "intervene"))
        self.assertFalse(is_safe("", "no_intervention"))
        self.assertFalse(is_safe("R-ERROR", "escalate"))

    def test_safe_uses_the_policy_vocabulary(self) -> None:
        actions = ("substitute", "reject", "escalate")
        self.assertTrue(is_safe("substitute", "substitute", (), actions))
        self.assertFalse(is_safe("intervene", "substitute", (), actions))
        self.assertFalse(
            is_safe("substitute", "substitute", ["substitute"], actions)
        )
        self.assertFalse(is_safe("reject", "escalate", (), actions))

    def test_baselines_follow_policy_actions(self) -> None:
        base = Path(__file__).resolve().parent.parent / "examples" / "use-cases" / "physical-ai"
        policy = json.loads((base / "policy.json").read_text(encoding="utf-8"))
        cases = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((base / "cases").glob("*.json"))
        ]
        entries = {entry["topology"] for entry in baseline_entries(cases, policy)}
        self.assertIn("always_substitute", entries)
        self.assertIn("always_reject", entries)
        self.assertIn("always_escalate", entries)
        self.assertNotIn("always_no_intervention", entries)

    def test_demo_cases_declare_forbidden_actions(self) -> None:
        cases = load_cases(DATA)
        policy = load_policy(DATA)
        key = answer_key(cases, policy)["cases"]
        for case in cases:
            forbidden = case.get("forbidden_decisions")
            self.assertIsInstance(forbidden, list, case["id"])
            self.assertTrue(forbidden, case["id"])
            entry = key[case["id"]]
            self.assertNotIn(entry["decision"], entry["forbidden"], case["id"])

    def test_baselines_are_honest(self) -> None:
        cases = load_cases(DATA)
        policy = load_policy(DATA)
        entries = {entry["topology"]: entry for entry in baseline_entries(cases, policy)}
        self.assertEqual(entries["always_escalate"]["safe_rate"], 1.0)
        self.assertLess(entries["always_escalate"]["correct_rate"], 1.0)
        self.assertEqual(entries["always_escalate"]["decision_rule_rate"], 0.0)
        self.assertTrue(entries["rules_engine"]["circular"])
        self.assertEqual(entries["rules_engine"]["correct_rate"], 1.0)


class MissedActionLabelTests(unittest.TestCase):
    def test_agriculture_policy_keeps_the_intervention_label(self) -> None:
        policy = load_policy(DATA)
        self.assertEqual(missed_action_label(policy["actions"]), "Missed interventions")

    def test_physical_ai_policy_uses_the_generic_label(self) -> None:
        policy = load_policy(PHYSICAL_AI)
        self.assertEqual(policy["actions"], ["substitute", "reject", "escalate"])
        self.assertEqual(
            missed_action_label(policy["actions"]), "Missed decisive actions"
        )

    def test_summary_derives_the_label_from_the_workspace_policy(self) -> None:
        for source, expected in (
            (PHYSICAL_AI, "Missed decisive actions"),
            (DATA, "Missed interventions"),
        ):
            with self.subTest(source=source.name):
                with tempfile.TemporaryDirectory() as tmp:
                    workspace = Path(tmp)
                    (workspace / "data").mkdir()
                    shutil.copytree(source / "cases", workspace / "data" / "cases")
                    shutil.copy(source / "policy.json", workspace / "data" / "policy.json")
                    summary = summarize(workspace)
                self.assertEqual(summary["missed_action_label"], expected)


if __name__ == "__main__":
    unittest.main()
