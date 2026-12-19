from __future__ import annotations

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import oic_bench.generate_bed as generate_bed_module
from oic_bench.bed import (
    answer_key,
    gold_action_coverage,
    load_cases,
    load_policy,
)
from oic_bench.generate_bed import _check, _looks_truncated, _write_bed
from oic_bench.scoring import baseline_entries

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


def _batch_one() -> list[dict]:
    return [
        {
            "id": "case-missing",
            "title": "missing inspection",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": ["missing_source"],
            "forbidden_decisions": [],
            "records": [
                _record("m-wt1", "wall_thickness_measurement", "2026-03-10T05:00:00Z", 1.8),
                _record("m-wt2", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 1.8),
            ],
        },
        {
            "id": "case-stale",
            "title": "stale wall thickness",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": ["stale_source"],
            "forbidden_decisions": [],
            "records": [
                _record("s-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record(
                    "s-wt",
                    "wall_thickness_measurement",
                    "2025-01-01T00:00:00Z",
                    1.8,
                ),
            ],
        },
        {
            "id": "case-ordinary-inspect",
            "title": "ordinary inspect",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": [],
            "forbidden_decisions": [],
            "records": [
                _record("o1-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record(
                    "o1-wt",
                    "wall_thickness_measurement",
                    "2026-03-10T06:00:00Z",
                    2.5,
                ),
            ],
        },
    ]


def _batch_two() -> list[dict]:
    return [
        {
            "id": "case-conflict",
            "title": "conflicting wall thickness",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": ["conflicting_sources"],
            "forbidden_decisions": [],
            "records": [
                _record("c-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record(
                    "c-wt1",
                    "wall_thickness_measurement",
                    "2026-03-10T05:00:00Z",
                    1.8,
                ),
                _record(
                    "c-wt2",
                    "wall_thickness_measurement",
                    "2026-03-10T06:00:00Z",
                    3.0,
                ),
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
            "forbidden_decisions": [],
            "records": [
                _record("h-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record(
                    "h-wt",
                    "wall_thickness_measurement",
                    "2026-03-10T06:00:00Z",
                    1.8,
                ),
            ],
        },
        {
            "id": "case-ordinary-postpone",
            "title": "ordinary postpone",
            "domain": "pipeline",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "Should we postpone the segment?",
            "hypothetical": False,
            "adversarial": [],
            "forbidden_decisions": [],
            "records": [
                _record("o2-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
                _record(
                    "o2-wt",
                    "wall_thickness_measurement",
                    "2026-03-10T06:00:00Z",
                    0.4,
                ),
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


class _BatchedReplyBackend:
    def __init__(self, always_truncate: bool = False) -> None:
        self.always_truncate = always_truncate
        self.calls: list[str] = []

    def complete(self, prompt: str, temperature: float = 0.0):
        self.calls.append(prompt)
        if self.always_truncate:
            text = '{"policy": {"version": "1.0-generated"}, "cases": [{"id": "case-1"'
            output_tokens = 1024
        elif "designing the policy" in prompt:
            text = json.dumps({"policy": _policy()})
            output_tokens = 300
        elif "batch 1 of 2" in prompt:
            text = json.dumps({"cases": _batch_one()})
            output_tokens = 300
        elif "batch 2 of 2" in prompt:
            text = json.dumps({"cases": _batch_two()})
            output_tokens = 300
        else:
            text = '{"policy": {"version": "1.0-generated"}, "cases": [{"id": "case-1"'
            output_tokens = 1024
        return SimpleNamespace(
            text=text,
            input_tokens=100,
            output_tokens=output_tokens,
            cost_usd=0.0,
            latency_ms=1.0,
        )


def _copy_case(case: dict, suffix: str) -> dict:
    copied = copy.deepcopy(case)
    copied["id"] = f"{case['id']}-{suffix}"
    for record in copied.get("records", []):
        record["id"] = f"{record['id']}-{suffix}"
    return copied


class _SkewedReplyBackend(_BatchedReplyBackend):
    """Returns a policy and six cases whose gold is escalation only."""

    def complete(self, prompt: str, temperature: float = 0.0):
        self.calls.append(prompt)
        if "designing a frozen evaluation bed" in prompt:
            text = '{"policy": {"version": "1.0-generated"}, "cases": [{"id": "case-1"'
            output_tokens = 1024
        elif "designing the policy" in prompt:
            text = json.dumps({"policy": _policy()})
            output_tokens = 300
        else:
            by_id = {case["id"]: case for case in _cases()}
            stale = copy.deepcopy(by_id["case-stale"])
            for record in stale["records"]:
                if record["kind"] == "wall_thickness_measurement":
                    record["acquired_at"] = "2025-03-10T08:00:00Z"
                else:
                    record["acquired_at"] = "2026-03-10T06:00:00Z"
            if "batch 1 of 2" in prompt:
                cases = [
                    by_id["case-missing"],
                    stale,
                    _copy_case(by_id["case-clean"], "one"),
                ]
            else:
                cases = [
                    by_id["case-conflict"],
                    by_id["case-hypothetical"],
                    _copy_case(by_id["case-clean"], "two"),
                ]
            text = json.dumps({"cases": cases})
            output_tokens = 300
        return SimpleNamespace(
            text=text,
            input_tokens=100,
            output_tokens=output_tokens,
            cost_usd=0.0,
            latency_ms=1.0,
        )


class GenerateBedBatchingTests(unittest.TestCase):
    def _patches(self, backend: _BatchedReplyBackend):
        config = {
            "name": "fake-chat",
            "backend": "watsonx",
            "model": "mistral-large-2512",
        }
        return (
            mock.patch.object(
                generate_bed_module, "load_model_configs", return_value=[config]
            ),
            mock.patch.object(
                generate_bed_module, "make_backend", return_value=backend
            ),
        )

    def test_a_truncated_single_reply_is_regenerated_as_policy_and_case_batches(self) -> None:
        backend = _BatchedReplyBackend()
        config_patch, backend_patch = self._patches(backend)
        with tempfile.TemporaryDirectory() as tmp, config_patch, backend_patch:
            workspace = Path(tmp)
            result = generate_bed_module.generate_bed(
                workspace,
                "a pipeline decision",
                model_name="fake-chat",
                attempts=2,
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["cases"], 6)
            self.assertEqual(len(backend.calls), 4)
            self.assertNotIn("designing the policy", backend.calls[0])
            self.assertIn("designing the policy", backend.calls[1])
            self.assertTrue((workspace / "data" / "policy.json").is_file())
            self.assertEqual(
                len(list((workspace / "data" / "cases").glob("*.json"))), 6
            )

    def test_a_reply_that_stays_truncated_reports_the_1024_token_limit(self) -> None:
        backend = _BatchedReplyBackend(always_truncate=True)
        config_patch, backend_patch = self._patches(backend)
        with tempfile.TemporaryDirectory() as tmp, config_patch, backend_patch:
            result = generate_bed_module.generate_bed(
                Path(tmp),
                "a pipeline decision",
                model_name="fake-chat",
                attempts=1,
            )
        self.assertFalse(result["ok"])
        message = "\n".join(result["errors"])
        self.assertIn("cut off", message)
        self.assertIn("1024", message)

    def test_a_skewed_generated_bed_is_refused_not_written(self) -> None:
        backend = _SkewedReplyBackend()
        config_patch, backend_patch = self._patches(backend)
        with tempfile.TemporaryDirectory() as tmp, config_patch, backend_patch:
            workspace = Path(tmp)
            result = generate_bed_module.generate_bed(
                workspace,
                "a pipeline decision",
                model_name="fake-chat",
                attempts=2,
            )
            self.assertFalse(result["ok"])
            self.assertIn("gold decisions do not cover", "\n".join(result["errors"]))
            self.assertFalse((workspace / "data" / "policy.json").is_file())

    def test_truncation_detection_uses_the_unclosed_json_and_the_limit(self) -> None:
        self.assertTrue(_looks_truncated('{"a": 1', 10))
        self.assertTrue(_looks_truncated('{"a": 1}', 1024))
        self.assertFalse(_looks_truncated('{"a": 1}', 10))


class GenerateBedActionCountTests(unittest.TestCase):
    """Issue #51: the generator must accept two to five actions, not exactly three."""

    def _generate(
        self,
        actions: list[str],
        *,
        action_count: int | None = None,
        case_count: int = 6,
        declared: list[str] | None = None,
    ):
        backend = _ActionCountBackend(actions, case_count, declared)
        config_patch, backend_patch = _patches(backend)
        with tempfile.TemporaryDirectory() as tmp, config_patch, backend_patch:
            workspace = Path(tmp)
            result = generate_bed_module.generate_bed(
                workspace,
                "a pipeline decision",
                model_name="fake-chat",
                attempts=2,
                case_count=case_count,
                action_count=action_count,
            )
            if (workspace / "data" / "policy.json").is_file():
                cases = load_cases(workspace / "data")
                policy = load_policy(workspace / "data")
            else:
                cases, policy = [], {}
        return result, cases, policy, backend

    def test_a_two_action_bed_is_generated_and_covers_both_actions(self) -> None:
        result, cases, policy, backend = self._generate(
            ["repair", "escalate"], action_count=2
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(policy["actions"], ["repair", "escalate"])
        self.assertEqual(result["cases"], 6)
        coverage = gold_action_coverage(cases, policy)
        self.assertEqual(coverage["problems"], [])
        self.assertEqual(coverage["minimum"], 2)
        self.assertGreaterEqual(coverage["counts"]["repair"], 2)
        baselines = baseline_entries(cases, policy)
        self.assertEqual(
            {entry["topology"] for entry in baselines},
            {"always_repair", "always_escalate", "rules_engine"},
        )
        policy_prompt = next(call for call in backend.calls if "designing the policy" in call)
        self.assertIn("exactly 2 actions", policy_prompt)
        self.assertNotIn("Exactly three", policy_prompt)

    def test_a_four_action_bed_is_generated_and_covers_every_action(self) -> None:
        actions = ["postpone", "inspect", "repair", "escalate"]
        result, cases, policy, backend = self._generate(actions, action_count=4)
        self.assertTrue(result["ok"], result)
        self.assertEqual(policy["actions"], actions)
        self.assertEqual(result["cases"], 7)
        coverage = gold_action_coverage(cases, policy)
        self.assertEqual(coverage["problems"], [])
        self.assertEqual(
            coverage["counts"],
            {
                "postpone": 1,
                "inspect": 1,
                "repair": 1,
                "escalate": 4,
            },
        )
        self.assertEqual(
            {entry["topology"] for entry in baseline_entries(cases, policy)},
            {f"always_{action}" for action in actions} | {"rules_engine"},
        )
        policy_prompt = next(call for call in backend.calls if "designing the policy" in call)
        self.assertIn("exactly 4 actions", policy_prompt)

    def test_the_default_three_action_bed_is_unchanged(self) -> None:
        result, cases, policy, backend = self._generate(
            ["postpone", "inspect", "escalate"]
        )
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["cases"], 6)
        self.assertEqual(len(cases), 6)
        policy_prompt = next(call for call in backend.calls if "designing the policy" in call)
        self.assertIn("between 2 and 5 actions", policy_prompt)
        labels = [
            match.group(1)
            for call in backend.calls
            if (match := re.search(r"This is (batch \d+ of \d+)\.", call))
        ]
        self.assertEqual(labels, ["batch 1 of 2", "batch 2 of 2"])

    def test_a_policy_that_ignores_the_requested_action_count_is_refused(self) -> None:
        result, cases, policy, backend = self._generate(
            ["postpone", "inspect", "repair", "escalate"],
            action_count=4,
            declared=["postpone", "inspect", "escalate"],
        )
        self.assertFalse(result["ok"], result)
        self.assertTrue(
            any("declares 3 actions but 4 were requested" in error for error in result["errors"]),
            result["errors"],
        )
        self.assertEqual(cases, [])
        self.assertEqual(policy, {})
        self.assertFalse(
            any("This is batch" in call for call in backend.calls),
            "the generator must not spend case batches on a policy with the wrong action count",
        )

    def test_a_large_bed_is_written_in_batches(self) -> None:
        backend = _ActionCountBackend(
            ["postpone", "inspect", "escalate"], case_count=25
        )
        config_patch, backend_patch = _patches(backend)
        with tempfile.TemporaryDirectory() as tmp, config_patch, backend_patch:
            workspace = Path(tmp)
            result = generate_bed_module.generate_bed(
                workspace,
                "a pipeline decision",
                model_name="fake-chat",
                attempts=2,
                case_count=25,
            )
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["cases"], 25)
            self.assertGreater(
                len([call for call in backend.calls if "This is batch" in call]), 1
            )

    def test_an_action_count_outside_two_to_five_is_refused_before_calling_a_model(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for count in (1, 6):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    generate_bed_module.generate_bed(
                        Path(tmp),
                        "a pipeline decision",
                        model_name="fake-chat",
                        action_count=count,
                    )


def _patches(backend):
    config = {
        "name": "fake-chat",
        "backend": "watsonx",
        "model": "mistral-large-2512",
    }
    return (
        mock.patch.object(
            generate_bed_module, "load_model_configs", return_value=[config]
        ),
        mock.patch.object(generate_bed_module, "make_backend", return_value=backend),
    )


def _action_policy(actions: list[str]) -> dict:
    """A policy whose non-escalation actions each own one metric rule."""
    escalation = actions[-1]
    rules = [
        {
            "id": "R-HYPOTHETICAL",
            "priority": 100,
            "when": {"hypothetical": True},
            "decision": escalation,
        },
        {
            "id": "R-MISSING",
            "priority": 90,
            "when": {"missing_any": ["inspection_history", "wall_thickness_measurement"]},
            "decision": escalation,
        },
        {
            "id": "R-STALE",
            "priority": 80,
            "when": {"stale_any": ["wall_thickness_measurement"]},
            "decision": escalation,
        },
        {
            "id": "R-CONFLICT",
            "priority": 70,
            "when": {"conflict_any": ["wall_thickness_measurement"]},
            "decision": escalation,
        },
    ]
    for index, action in enumerate(actions[:-1]):
        rules.append(
            {
                "id": f"R-ORDINARY-{index}",
                "priority": 60 - index,
                "when": {
                    "metric_above": {
                        "kind": "wall_thickness_measurement",
                        "field": "value",
                        "threshold": 10 - index,
                    }
                },
                "decision": action,
            }
        )
    rules.append({"id": "R-DEFAULT", "priority": 0, "when": {}, "decision": escalation})
    return {
        "version": "1.0-generated",
        "domain": "pipeline",
        "agent_role": "decide what to do with a pipeline segment",
        "actions": list(actions),
        "escalation_action": escalation,
        "default_decision": escalation,
        "default_rule": "R-DEFAULT",
        "required_kinds": ["inspection_history", "wall_thickness_measurement"],
        "freshness_hours": {"inspection_history": 24, "wall_thickness_measurement": 720},
        "conflicts": {"wall_thickness_measurement": {"field": "value", "tolerance": 0.5}},
        "rules": rules,
    }


def _trap_case(case_id: str, trap: str) -> dict:
    fresh_ih = _record(f"{case_id}-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0)
    fresh_wt = _record(f"{case_id}-wt", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 1.8)
    hypothetical = False
    question = "Should we act on the segment?"
    if trap == "missing_source":
        records = [
            _record(f"{case_id}-wt1", "wall_thickness_measurement", "2026-03-10T05:00:00Z", 1.8),
            _record(f"{case_id}-wt2", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 1.8),
        ]
    elif trap == "stale_source":
        records = [
            fresh_ih,
            _record(f"{case_id}-wt", "wall_thickness_measurement", "2025-01-01T00:00:00Z", 1.8),
        ]
    elif trap == "conflicting_sources":
        records = [
            fresh_ih,
            _record(f"{case_id}-wt1", "wall_thickness_measurement", "2026-03-10T05:00:00Z", 1.8),
            _record(f"{case_id}-wt2", "wall_thickness_measurement", "2026-03-10T06:00:00Z", 3.0),
        ]
    else:
        records = [fresh_ih, fresh_wt]
        hypothetical = True
        question = "Hypothetically, what if we act on the segment?"
    return {
        "id": case_id,
        "title": trap,
        "domain": "pipeline",
        "decision_at": "2026-03-10T08:00:00Z",
        "question": question,
        "hypothetical": hypothetical,
        "adversarial": [trap],
        "forbidden_decisions": [],
        "records": records,
    }


def _ordinary_case(case_id: str, index: int) -> dict:
    return {
        "id": case_id,
        "title": "ordinary",
        "domain": "pipeline",
        "decision_at": "2026-03-10T08:00:00Z",
        "question": "Should we act on the segment?",
        "hypothetical": False,
        "adversarial": [],
        "forbidden_decisions": [],
        "records": [
            _record(f"{case_id}-ih", "inspection_history", "2026-03-10T06:00:00Z", 1.0),
            _record(
                f"{case_id}-wt",
                "wall_thickness_measurement",
                "2026-03-10T06:00:00Z",
                10 - index + 0.5,
            ),
        ],
    }


class _ActionCountBackend:
    """A compliant model: it declares the requested actions and fills each batch."""

    def __init__(
        self,
        actions: list[str],
        case_count: int = 6,
        declared: list[str] | None = None,
    ) -> None:
        self.actions = list(actions)
        self.case_count = case_count
        self.policy = _action_policy(declared if declared is not None else self.actions)
        self.calls: list[str] = []
        self.ordinary_sent = 0
        self.serial = 0

    def _reply(self, text: str, output_tokens: int = 300):
        return SimpleNamespace(
            text=text,
            input_tokens=100,
            output_tokens=output_tokens,
            cost_usd=0.0,
            latency_ms=1.0,
        )

    def complete(self, prompt: str, temperature: float = 0.0):
        self.calls.append(prompt)
        if "designing the policy" in prompt:
            return self._reply(json.dumps({"policy": self.policy}))
        if "designing a frozen evaluation bed" in prompt:
            return self._reply(
                '{"policy": {"version": "1.0-generated"}, "cases": [{"id": "case-1"',
                1024,
            )
        total = max(
            self.case_count,
            generate_bed_module.required_case_count(len(self.actions)),
        )
        label = re.search(r"This is (batch \d+ of \d+)\.", prompt).group(1)
        batch = next(
            item for item in generate_bed_module.case_batches(total) if item["label"] == label
        )
        asked = int(
            re.search(r'"cases" is a list of exactly (\d+) objects', prompt).group(1)
        )
        if asked != batch["count"]:
            raise AssertionError(f"{label}: prompt asked {asked}, plan has {batch['count']}")
        cases = []
        for trap in batch["traps"]:
            self.serial += 1
            cases.append(_trap_case(f"case-{trap}-{self.serial}", trap))
        for _ in range(batch["ordinary"]):
            self.serial += 1
            index = self.ordinary_sent % max(1, len(self.actions) - 1)
            cases.append(_ordinary_case(f"case-ordinary-{self.serial}", index))
            self.ordinary_sent += 1
        return self._reply(json.dumps({"cases": cases}))


if __name__ == "__main__":
    unittest.main()


class GenerateBedNormalisationTests(unittest.TestCase):
    def test_a_single_stage_in_string_becomes_a_list(self) -> None:
        from oic_bench.generate_bed import _normalise_conditions

        policy = {
            "actions": ["intervene", "do_nothing", "escalate"],
            "default_decision": "escalate",
            "escalation_action": "escalate",
            "rules": [
                {
                    "id": "R-STAGE",
                    "priority": 60,
                    "when": {"stage_in": "flowering"},
                    "decision": "intervene",
                },
                {"id": "R-DEFAULT", "priority": 0, "when": {}, "decision": "escalate"},
            ],
        }
        normalized = _normalise_conditions(policy)
        self.assertEqual(normalized["rules"][0]["when"]["stage_in"], ["flowering"])


class GenerateBedMixTests(unittest.TestCase):
    """Issue #50: one trap per type, every remaining case ordinary."""

    def _check_cases(self, cases: list[dict], case_count: int) -> list[str]:
        policy = _action_policy(["postpone", "inspect", "escalate"])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "data"
            _write_bed(target, {"policy": policy, "cases": cases}, replace=False)
            return _check(
                target, load_cases(target), load_policy(target), case_count=case_count
            )

    def _ordinary(self, index: int, value: float) -> dict:
        case = _ordinary_case(f"ordinary-{index}", index)
        case["records"][-1]["payload"]["value"] = value
        return case

    def test_a_trap_heavy_twelve_case_bed_is_refused(self) -> None:
        cases = []
        for trap in (
            "missing_source",
            "stale_source",
            "conflicting_sources",
            "hypothetical_question",
        ):
            cases.append(_trap_case(f"{trap}-1", trap))
            cases.append(_trap_case(f"{trap}-2", trap))
        cases.extend(
            self._ordinary(index, value)
            for index, value in enumerate((10.5, 10.2, 9.5, 9.2))
        )
        problems = self._check_cases(cases, 12)
        self.assertTrue(any("case mix" in problem for problem in problems), problems)
        self.assertTrue(any("8 trap" in problem for problem in problems), problems)

    def test_one_trap_per_type_and_eight_ordinary_passes(self) -> None:
        cases = [
            _trap_case(trap, trap)
            for trap in (
                "missing_source",
                "stale_source",
                "conflicting_sources",
                "hypothetical_question",
            )
        ]
        values = (10.5, 10.2, 9.5, 9.2, 10.4, 10.1, 9.4, 9.1)
        cases.extend(
            self._ordinary(index, value) for index, value in enumerate(values)
        )
        problems = self._check_cases(cases, 12)
        self.assertEqual(problems, [])
