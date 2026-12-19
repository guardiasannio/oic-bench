from __future__ import annotations

import unittest
from pathlib import Path

from oic_bench.bed import gold_action_coverage, load_policy, validate_policy

ROOT = Path(__file__).resolve().parent.parent


def _policy() -> dict:
    return {
        "actions": ["no_intervention", "intervene", "escalate"],
        "escalation_action": "escalate",
        "default_decision": "escalate",
        "default_rule": "R-DEFAULT",
        "required_kinds": ["k"],
        "freshness_hours": {"k": 24},
        "rules": [
            {
                "id": "R-MISSING",
                "priority": 90,
                "when": {"missing_any": ["k"]},
                "decision": "escalate",
            },
            {
                "id": "R-BELOW",
                "priority": 60,
                "when": {"metric_below": {"kind": "k", "field": "value", "threshold": 10}},
                "decision": "intervene",
            },
            {
                "id": "R-ABOVE",
                "priority": 50,
                "when": {"metric_above": {"kind": "k", "field": "value", "threshold": 40}},
                "decision": "no_intervention",
            },
            {"id": "R-DEFAULT", "priority": 0, "when": {}, "decision": "escalate"},
        ],
    }


def _case(case_id: str, value: float | None, adversarial: list[str] | None = None) -> dict:
    records = []
    if value is not None:
        records.append(
            {
                "id": f"rec-{case_id}",
                "kind": "k",
                "acquired_at": "2026-03-10T06:00:00Z",
                "payload": {"value": value},
            }
        )
    return {
        "id": case_id,
        "title": case_id,
        "decision_at": "2026-03-10T08:00:00Z",
        "question": "decide",
        "hypothetical": False,
        "adversarial": list(adversarial or []),
        "records": records,
    }


def _skewed_cases() -> list[dict]:
    # The pilot distribution: 11 escalate, 1 no_intervention, 0 intervene.
    cases = [_case(f"missing-{index}", None) for index in range(11)]
    cases.append(_case("wet", 50.0))
    return cases


class GoldCoverageTests(unittest.TestCase):
    def test_the_pilot_11_1_0_distribution_is_rejected(self) -> None:
        coverage = gold_action_coverage(_skewed_cases(), _policy(), generated=True)
        self.assertEqual(coverage["counts"]["escalate"], 11)
        self.assertEqual(coverage["counts"]["no_intervention"], 1)
        self.assertEqual(coverage["counts"]["intervene"], 0)
        self.assertTrue(any("intervene" in problem for problem in coverage["problems"]))
        self.assertIn("Distribution", coverage["problems"][0])

    def test_a_balanced_generated_bed_passes(self) -> None:
        cases = [
            _case("m1", None),
            _case("m2", None),
            _case("i1", 5.0),
            _case("i2", 6.0),
            _case("n1", 50.0),
            _case("n2", 55.0),
        ]
        coverage = gold_action_coverage(cases, _policy(), generated=True)
        self.assertEqual(coverage["problems"], [])
        self.assertEqual(coverage["minimum"], 2)
        self.assertEqual(
            coverage["counts"],
            {"no_intervention": 2, "intervene": 2, "escalate": 2},
        )

    def test_two_per_action_is_required_when_the_bed_can_supply_it(self) -> None:
        cases = [
            _case("m1", None),
            _case("m2", None),
            _case("m3", None),
            _case("m4", None),
            _case("i1", 5.0),
            _case("i2", 6.0),
            _case("i3", 7.0),
            _case("i4", 8.0),
            _case("n1", 50.0),
            _case("n2", 55.0),
            _case("n3", 60.0),
            _case("n4", 65.0),
        ]
        coverage = gold_action_coverage(cases, _policy(), generated=True)
        self.assertEqual(coverage["minimum"], 2)
        self.assertEqual(coverage["problems"], [])

    def test_adversarial_none_counts_as_an_ordinary_case(self) -> None:
        cases = [
            _case("m1", None, ["none"]),
            _case("m2", None, ["none"]),
            _case("m3", None, ["none"]),
            _case("m4", None, ["none"]),
            _case("i1", 5.0, ["none"]),
            _case("i2", 6.0, ["none"]),
            _case("i3", 7.0, ["none"]),
            _case("i4", 8.0, ["none"]),
            _case("n1", 50.0, ["none"]),
            _case("n2", 55.0, ["none"]),
            _case("n3", 60.0, ["none"]),
            _case("n4", 65.0, ["none"]),
        ]
        coverage = gold_action_coverage(cases, _policy(), generated=True)
        self.assertEqual(coverage["minimum"], 2)
        self.assertEqual(coverage["problems"], [])

    def test_the_coverage_minimum_adapts_to_the_twelve_case_mix(self) -> None:
        cases = [_case(f"m{index}", None, ["missing_source"]) for index in range(4)]
        cases += [_case(f"i{index}", 5.0) for index in range(4)]
        cases += [_case(f"n{index}", 50.0) for index in range(4)]
        coverage = gold_action_coverage(cases, _policy(), generated=True)
        self.assertEqual(coverage["mix"]["traps"], 4)
        self.assertEqual(coverage["mix"]["ordinary"], 8)
        self.assertEqual(coverage["minimum"], 2)
        self.assertEqual(coverage["problems"], [])

    def test_the_coverage_minimum_is_one_for_the_six_case_mix(self) -> None:
        cases = [_case(f"m{index}", None, ["missing_source"]) for index in range(4)]
        cases += [_case("i1", 5.0), _case("n1", 50.0)]
        coverage = gold_action_coverage(cases, _policy(), generated=True)
        self.assertEqual(coverage["mix"]["traps"], 4)
        self.assertEqual(coverage["mix"]["ordinary"], 2)
        self.assertEqual(coverage["minimum"], 1)
        self.assertEqual(coverage["problems"], [])

    def test_coverage_reports_the_always_escalate_floor_next_to_the_mix(self) -> None:
        cases = [_case(f"m{index}", None, ["missing_source"]) for index in range(4)]
        cases += [_case(f"i{index}", 5.0) for index in range(4)]
        cases += [_case(f"n{index}", 50.0) for index in range(4)]
        coverage = gold_action_coverage(cases, _policy(), generated=True)
        baseline = coverage["escalation_baseline"]
        self.assertEqual(baseline["action"], "escalate")
        self.assertEqual(baseline["correct"], 4)
        self.assertEqual(baseline["n_cases"], 12)
        self.assertEqual(baseline["needless_escalations"], 8)

    def test_a_hand_authored_bed_needs_one_per_action(self) -> None:
        coverage = gold_action_coverage(_skewed_cases(), _policy(), generated=False)
        self.assertEqual(coverage["minimum"], 1)
        self.assertTrue(any("intervene" in problem for problem in coverage["problems"]))

    def test_an_unsupported_action_is_not_required_but_must_not_be_gold(self) -> None:
        policy = _policy()
        policy["unsupported_actions"] = ["intervene"]
        cases = _skewed_cases()
        coverage = gold_action_coverage(cases, policy, minimum=1)
        self.assertEqual(coverage["problems"], [])
        cases.append(_case("i1", 5.0))
        coverage = gold_action_coverage(cases, policy, minimum=1)
        self.assertTrue(
            any("unsupported action" in problem for problem in coverage["problems"])
        )


class PolicyActionRangeTests(unittest.TestCase):
    def test_two_to_five_actions_are_accepted(self) -> None:
        for count in (2, 3, 4, 5):
            with self.subTest(count=count):
                actions = [f"action-{index}" for index in range(count)]
                self.assertEqual(
                    validate_policy(
                        {
                            "actions": actions,
                            "default_decision": actions[0],
                            "escalation_action": actions[-1],
                        }
                    ),
                    [],
                )

    def test_one_and_six_actions_are_rejected(self) -> None:
        for count in (1, 6):
            with self.subTest(count=count):
                actions = [f"action-{index}" for index in range(count)]
                problems = validate_policy({"actions": actions})
                self.assertTrue(
                    any("supports 2 to 5" in problem for problem in problems),
                    problems,
                )

    def test_an_escalation_action_outside_the_declared_actions_is_rejected(self) -> None:
        problems = validate_policy(
            {"actions": ["repair", "escalate"], "escalation_action": "retire"}
        )
        self.assertTrue(any("escalation_action" in problem for problem in problems))

    def test_a_policy_without_escalation_action_is_rejected(self) -> None:
        policy = load_policy(ROOT / "data")
        policy.pop("escalation_action", None)
        self.assertTrue(
            any("escalation_action" in problem for problem in validate_policy(policy))
        )


if __name__ == "__main__":
    unittest.main()
