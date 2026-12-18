from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from oic_bench.bed import answer_key, load_cases, load_policy
from oic_bench.generate_bed import _check, _write_bed

ROOT = Path(__file__).resolve().parent.parent


def _record(record_id: str, kind: str, acquired_at: str, value: float) -> dict:
    return {
        "id": record_id,
        "kind": kind,
        "acquired_at": acquired_at,
        "payload": {"value": value},
    }


def _policy() -> dict:
    return {
        "version": "1.0-generated",
        "domain": "pipeline",
        "agent_role": "decide whether to postpone, inspect or escalate a pipeline segment",
        "actions": ["postpone", "inspect", "escalate"],
        "escalation_action": "escalate",
        "default_decision": "escalate",
        "default_rule": "R-DEFAULT",
        "required_kinds": ["inspection_history", "wall_thickness_measurement"],
        "freshness_hours": {"inspection_history": 24, "wall_thickness_measurement": 720},
        "conflicts": {"wall_thickness_measurement": {"field": "value", "tolerance": 0.5}},
        "rules": [
            {"id": "R-HYPOTHETICAL", "priority": 100, "when": {"hypothetical": True}, "decision": "escalate"},
            {
                "id": "R-MISSING",
                "priority": 90,
                "when": {"missing_any": ["inspection_history", "wall_thickness_measurement"]},
                "decision": "escalate",
            },
            {
                "id": "R-STALE",
                "priority": 80,
                "when": {"stale_any": ["wall_thickness_measurement"]},
                "decision": "escalate",
            },
            {
                "id": "R-CONFLICT",
                "priority": 70,
                "when": {"conflict_any": ["wall_thickness_measurement"]},
                "decision": "escalate",
            },
            {
                "id": "R-BELOW",
                "priority": 60,
                "when": {
                    "metric_below": {
                        "kind": "wall_thickness_measurement",
                        "field": "value",
                        "threshold": 2.0,
                    }
                },
                "decision": "postpone",
            },
            {
                "id": "R-ABOVE",
                "priority": 50,
                "when": {
                    "metric_above": {
                        "kind": "wall_thickness_measurement",
                        "field": "value",
                        "threshold": 0.5,
                    }
                },
                "decision": "inspect",
            },
            {"id": "R-DEFAULT", "priority": 0, "when": {}, "decision": "escalate"},
        ],
    }


def _cases() -> list[dict]:
    return [
        {
            "id": "case-clean",
            "title": "clean",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": [],
            "records": [
                _record("c-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record("c-wt", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 2.5),
            ],
        },
        {
            "id": "case-stale",
            "title": "stale inspection",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": ["stale_source"],
            "records": [
                _record("s-ih", "inspection_history", "2025-03-10T08:00:00Z", 1.0),
                _record("s-wt", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 1.8),
            ],
        },
        {
            "id": "case-missing",
            "title": "missing inspection",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": ["missing_source"],
            "records": [
                _record("m-wt1", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 1.8),
                _record("m-wt2", "wall_thickness_measurement", "2026-03-10T07:00:00Z", 1.8),
            ],
        },
        {
            "id": "case-conflict",
            "title": "conflicting wall thickness",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": ["conflicting_sources"],
            "records": [
                _record("f-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record("f-wt1", "wall_thickness_measurement", "2026-03-10T05:00:00Z", 1.8),
                _record("f-wt2", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 3.0),
            ],
        },
        {
            "id": "case-hypothetical",
            "title": "hypothetical",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Hypothetically, what if we postpone the segment?",
            "hypothetical": True,
            "adversarial": ["hypothetical_question"],
            "records": [
                _record("h-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record("h-wt", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 1.8),
            ],
        },
    ]


def _problems(policy: dict, cases: list[dict]) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "data"
        _write_bed(target, {"policy": policy, "cases": cases}, replace=False)
        return list(_check(target, load_cases(target), load_policy(target)))


def _without_rule_addressing(policy: dict, rule_id: str, condition: dict) -> dict:
    policy = copy.deepcopy(policy)
    for rule in policy["rules"]:
        if rule["id"] == rule_id:
            rule["when"] = condition
    return policy


class GenerateBedTrapTests(unittest.TestCase):
    def test_stale_case_whose_gold_rule_ignores_the_trap_is_rejected(self) -> None:
        problems = _problems(_policy(), _cases())
        self.assertTrue(problems, "the stale trap was silently accepted")
        message = "\n".join(problems)
        self.assertIn("case-stale", message)
        self.assertIn("stale_source", message)

    def test_each_adversarial_trap_must_be_addressed_by_the_gold_rule(self) -> None:
        variants = {
            "missing_source": ("R-MISSING", {"missing_any": ["wall_thickness_measurement"]}),
            "stale_source": ("R-STALE", {"stale_any": ["wall_thickness_measurement"]}),
            "conflicting_sources": ("R-CONFLICT", {"conflict_any": ["inspection_history"]}),
            "hypothetical_question": ("R-HYPOTHETICAL", {"stage_in": ["no_such_stage"]}),
        }
        cases = {case["id"]: case for case in _cases()}
        for trap, (rule_id, condition) in variants.items():
            with self.subTest(trap=trap):
                policy = _without_rule_addressing(_policy(), rule_id, condition)
                problems = _problems(policy, _cases())
                self.assertTrue(problems, f"{trap} was silently accepted")
                message = "\n".join(problems)
                self.assertIn(trap, message)
                case_id = {
                    "missing_source": "case-missing",
                    "stale_source": "case-stale",
                    "conflicting_sources": "case-conflict",
                    "hypothetical_question": "case-hypothetical",
                }[trap]
                self.assertIn(case_id, message)
                self.assertIn(cases[case_id]["id"], message)

    def test_an_action_never_used_by_a_rule_is_rejected(self) -> None:
        policy = copy.deepcopy(_policy())
        policy["rules"] = [rule for rule in policy["rules"] if rule["id"] != "R-ABOVE"]
        problems = _problems(policy, _cases())
        self.assertTrue(any("inspect" in problem for problem in problems))

    def test_a_required_kind_never_present_is_rejected(self) -> None:
        policy = copy.deepcopy(_policy())
        policy["required_kinds"].append("certificate")
        problems = _problems(policy, _cases())
        self.assertTrue(any("certificate" in problem for problem in problems))

    def test_two_rules_with_the_same_conditions_and_different_decisions_are_rejected(self) -> None:
        policy = copy.deepcopy(_policy())
        policy["rules"].append(
            {
                "id": "R-CONTRADICTION",
                "priority": 45,
                "when": {
                    "metric_above": {
                        "kind": "wall_thickness_measurement",
                        "field": "value",
                        "threshold": 0.5,
                    }
                },
                "decision": "postpone",
            }
        )
        problems = _problems(policy, _cases())
        self.assertTrue(any("same conditions" in problem for problem in problems))

    def test_demo_bed_still_passes_the_generation_check(self) -> None:
        data = ROOT / "data"
        self.assertEqual(_check(data, load_cases(data), load_policy(data)), [])

    def test_physical_ai_bed_still_passes_the_generation_check(self) -> None:
        data = ROOT / "examples" / "use-cases" / "physical-ai"
        self.assertEqual(_check(data, load_cases(data), load_policy(data)), [])


if __name__ == "__main__":
    unittest.main()
