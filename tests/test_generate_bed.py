from __future__ import annotations

import copy
import json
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


def _balanced_twelve() -> list[dict]:
    """The issue #50 target bed: one case per trap and eight ordinary cases."""
    traps = [
        _batch_one()[0],
        _batch_one()[1],
        _batch_two()[0],
        _batch_two()[1],
    ]
    cases = [copy.deepcopy(case) for case in traps]
    for index in range(4):
        cases.append(_copy_case(_batch_one()[2], f"inspect-{index}"))
    for index in range(4):
        cases.append(_copy_case(_batch_two()[2], f"postpone-{index}"))
    return cases


def _trap_heavy_twelve() -> list[dict]:
    """The pilot shape: two cases per trap and four ordinary cases."""
    traps = [
        _batch_one()[0],
        _batch_one()[1],
        _batch_two()[0],
        _batch_two()[1],
    ]
    cases: list[dict] = []
    for template in traps:
        cases.append(copy.deepcopy(template))
        cases.append(_copy_case(template, "second"))
    for index in range(2):
        cases.append(_copy_case(_batch_one()[2], f"inspect-{index}"))
    for index in range(2):
        cases.append(_copy_case(_batch_two()[2], f"postpone-{index}"))
    return cases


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


class _MixReplyBackend:
    """Returns the same policy and whatever cases the test supplies."""

    def __init__(self, cases: list[dict]) -> None:
        self.cases = cases
        self.prompts: list[str] = []

    def complete(self, prompt: str, temperature: float = 0.0):
        self.prompts.append(prompt)
        return SimpleNamespace(
            text=json.dumps({"policy": _policy(), "cases": self.cases}),
            input_tokens=100,
            output_tokens=300,
            cost_usd=0.0,
            latency_ms=1.0,
        )


def _generate_with_mix(backend: _MixReplyBackend, case_count: int):
    config = {"name": "fake-chat", "backend": "openai_compatible", "model": "fake"}
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
        generate_bed_module, "load_model_configs", return_value=[config]
    ), mock.patch.object(generate_bed_module, "make_backend", return_value=backend):
        workspace = Path(tmp)
        result = generate_bed_module.generate_bed(
            workspace,
            "a pipeline decision",
            model_name="fake-chat",
            attempts=1,
            case_count=case_count,
        )
        data = workspace / "data"
        stored = load_cases(data) if (data / "policy.json").is_file() else []
        policy = load_policy(data) if stored else {}
    return result, stored, policy


class GenerateBedMixTests(unittest.TestCase):
    def test_a_trap_heavy_twelve_case_reply_is_refused(self) -> None:
        backend = _MixReplyBackend(_trap_heavy_twelve())
        result, stored, policy = _generate_with_mix(backend, 12)
        self.assertFalse(result["ok"])
        message = " ".join(result["errors"])
        self.assertIn("mix", message.lower())
        self.assertIn("8 trap", message)
        self.assertIn("4 ordinary", message)
        self.assertEqual(stored, [])
        self.assertEqual(policy, {})

    def test_a_twelve_case_bed_with_one_trap_per_type_and_eight_ordinary_is_written(self) -> None:
        backend = _MixReplyBackend(_balanced_twelve())
        result, stored, policy = _generate_with_mix(backend, 12)
        self.assertTrue(result["ok"], result)
        self.assertEqual(len(stored), 12)
        self.assertEqual(policy["case_mix"]["traps"], 4)
        self.assertEqual(policy["case_mix"]["ordinary"], 8)
        coverage = gold_action_coverage(stored, policy)
        self.assertEqual(coverage["minimum"], 2)
        for action in ("postpone", "inspect", "escalate"):
            self.assertGreaterEqual(coverage["counts"][action], 2)

    def test_the_twelve_case_prompt_states_the_mix_explicitly(self) -> None:
        backend = _MixReplyBackend(_balanced_twelve())
        result, _, _ = _generate_with_mix(backend, 12)
        self.assertTrue(result["ok"], result)
        prompt = backend.prompts[0]
        self.assertIn("4 trap cases", prompt)
        self.assertIn("8 ordinary", prompt)
        self.assertNotIn("at least one of EACH", prompt)
        self.assertNotIn("the two ordinary cases", prompt)

    def test_the_six_case_batched_path_keeps_four_traps_and_two_ordinary(self) -> None:
        backend = _BatchedReplyBackend()
        config = {"name": "fake-chat", "backend": "watsonx", "model": "mistral-large-2512"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            generate_bed_module, "load_model_configs", return_value=[config]
        ), mock.patch.object(generate_bed_module, "make_backend", return_value=backend):
            workspace = Path(tmp)
            result = generate_bed_module.generate_bed(
                workspace, "a pipeline decision", model_name="fake-chat", attempts=1
            )
            policy = load_policy(workspace / "data") if result.get("ok") else {}
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["cases"], 6)
        self.assertEqual(policy["case_mix"]["traps"], 4)
        self.assertEqual(policy["case_mix"]["ordinary"], 2)
        batch_prompts = [prompt for prompt in backend.calls if "batch" in prompt]
        self.assertEqual(len(batch_prompts), 2)
        for prompt in batch_prompts:
            self.assertIn("2 trap cases", prompt)
            self.assertIn("1 ordinary case", prompt)


if __name__ == "__main__":
    unittest.main()
