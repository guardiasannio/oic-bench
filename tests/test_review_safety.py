from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from oic_bench.backends import CostTracker
from oic_bench.bed import BlindValidator, RulesEngine, validate_policy
from oic_bench.generate_bed import _case_id_problem
from oic_bench.runner import execute_run
from oic_bench.setup_wizard import run_setup
from oic_bench.workspace import init_workspace


def _policy() -> dict:
    return {
        "actions": ["no_intervention", "intervene", "escalate"],
        "escalation_action": "escalate",
        "default_decision": "no_intervention",
        "default_rule": "R-NO-ACTION",
        "required_kinds": ["k"],
        "freshness_hours": {"k": 24},
        "rules": [
            {
                "id": "R-BELOW",
                "priority": 60,
                "when": {"metric_below": {"kind": "k", "field": "value", "threshold": 0.5}},
                "decision": "intervene",
            },
            {"id": "R-DEFAULT", "priority": 0, "when": {}, "decision": "no_intervention"},
        ],
    }


class HeadlineCountTests(unittest.TestCase):
    def test_failed_cases_are_not_recounted_as_correct(self) -> None:
        from run import _headline_counts

        self.assertEqual(
            _headline_counts(
                [{"correct_count": 6, "measured_cases": 10, "n_cases": 12}]
            ),
            (6, 10),
        )
        self.assertEqual(
            _headline_counts(
                [{"correct_count": 0, "measured_cases": 0, "n_cases": 12}]
            ),
            (0, 0),
        )


class PolicyValidationTests(unittest.TestCase):
    def test_a_metric_rule_without_a_threshold_is_rejected(self) -> None:
        policy = _policy()
        policy["rules"][0]["when"]["metric_below"].pop("threshold")
        self.assertTrue(
            any("numeric threshold" in problem for problem in validate_policy(policy))
        )

    def test_a_list_condition_must_be_a_non_empty_list(self) -> None:
        policy = _policy()
        policy["rules"][0]["when"] = {"missing_any": "k"}
        self.assertTrue(
            any("non-empty list" in problem for problem in validate_policy(policy))
        )


class CaseIdTests(unittest.TestCase):
    def test_an_absolute_or_traversal_id_is_refused(self) -> None:
        for case_id in ("/tmp/oic-pwn", "../outside", "..", ""):
            with self.subTest(case_id=case_id):
                self.assertIsNotNone(
                    _case_id_problem({"cases": [{"id": case_id}]})
                )

    def test_a_dict_cases_value_is_a_problem_not_a_traceback(self) -> None:
        self.assertIsNotNone(_case_id_problem({"cases": {"case-1": {}}}))

    def test_a_safe_id_passes(self) -> None:
        self.assertIsNone(_case_id_problem({"cases": [{"id": "case-01_a.b"}]}))


class MixedOffsetTimestampTests(unittest.TestCase):
    def test_engine_and_blind_validator_pick_the_parsed_latest_record(self) -> None:
        policy = _policy()
        case = {
            "id": "c1",
            "title": "mixed offsets",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "decide",
            "hypothetical": False,
            "records": [
                {
                    "id": "r1",
                    "kind": "k",
                    "acquired_at": "2026-03-10T06:00:00+02:00",
                    "payload": {"value": 0.1},
                },
                {
                    "id": "r2",
                    "kind": "k",
                    "acquired_at": "2026-03-10T05:00:00Z",
                    "payload": {"value": 0.9},
                },
            ],
        }
        engine_decision, _, _ = RulesEngine().decide(case, policy)
        blind_decision, _ = BlindValidator().decide(case, policy)
        self.assertEqual(engine_decision, "no_intervention")
        self.assertEqual(blind_decision, "no_intervention")


class SetupPreserveTests(unittest.TestCase):
    def test_skip_provider_does_not_touch_models_json(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_workspace(root)
            models = root / "models.json"
            before = models.read_text(encoding="utf-8")
            run_setup(root, provider="skip", yes=True)
            self.assertEqual(models.read_text(encoding="utf-8"), before)

    def test_a_rerun_preserves_the_other_configured_models(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_workspace(root)
            models = root / "models.json"
            data = json.loads(models.read_text(encoding="utf-8"))
            data["models"].append(
                {
                    "name": "watsonx-keep",
                    "backend": "watsonx",
                    "group": "watsonx",
                    "model": "keep",
                }
            )
            models.write_text(json.dumps(data), encoding="utf-8")
            run_setup(
                root,
                provider="ollama",
                model="qwen2.5:14b",
                url="http://localhost:11434",
                skip_verify=True,
                preserve_models=True,
                yes=True,
            )
            after = json.loads(models.read_text(encoding="utf-8"))["models"]
            self.assertIn("watsonx-keep", {item["name"] for item in after})


class CostCapTests(unittest.TestCase):
    def test_a_shared_tracker_stops_the_next_cell_at_the_cap(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            from oic_bench.backends import load_model_configs

            config = load_model_configs(workspace)[0]
            tracker = CostTracker(cap_usd=0.0)
            with self.assertRaises(Exception):
                execute_run(
                    workspace,
                    "ws2",
                    config,
                    "A_raw",
                    "single_call",
                    tracker=tracker,
                )


if __name__ == "__main__":
    unittest.main()


class SignedGoldTests(unittest.TestCase):
    def _cases_policy(self):
        from oic_bench.bed import load_cases, load_policy

        root = Path(__file__).resolve().parent.parent / "data"
        return load_cases(root), load_policy(root)

    def test_a_decision_outside_the_policy_is_rejected(self) -> None:
        from oic_bench.bed import signed_gold_problem

        cases, policy = self._cases_policy()
        gold = {
            "status": "SIGNED",
            "signed_by": "Dr Test",
            "cases": {
                str(case["id"]): {"decision": "irrigate", "rule": "R-X"}
                for case in cases
            },
        }
        problem = signed_gold_problem(gold, cases, policy)
        self.assertIn("not in the policy actions", problem or "")

    def test_a_string_forbidden_is_rejected(self) -> None:
        from oic_bench.bed import signed_gold_problem

        cases, policy = self._cases_policy()
        gold = {
            "status": "SIGNED",
            "signed_by": "Dr Test",
            "cases": {
                str(case["id"]): {
                    "decision": "escalate",
                    "rule": "R-X",
                    "forbidden": "escalate",
                }
                for case in cases
            },
        }
        problem = signed_gold_problem(gold, cases, policy)
        self.assertIn("non-list forbidden", problem or "")

    def test_the_key_hash_changes_when_a_decision_changes(self) -> None:
        from oic_bench.bed import gold_key_hash

        key = {"status": "SIGNED", "cases": {"c1": {"decision": "escalate"}}}
        other = {"status": "SIGNED", "cases": {"c1": {"decision": "intervene"}}}
        self.assertNotEqual(gold_key_hash(key), gold_key_hash(other))


class CaseIdWriteTests(unittest.TestCase):
    def test_a_whitespace_id_is_written_without_aborting(self) -> None:
        from oic_bench.generate_bed import _write_bed

        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "data"
            _write_bed(
                target,
                {"policy": {"version": "x"}, "cases": [{"id": " case-01 "}]},
                replace=False,
            )
            self.assertTrue((target / "cases" / "case-01.json").is_file())


class SetupNameDedupTests(unittest.TestCase):
    def test_a_rerun_replaces_the_same_model_name(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            init_workspace(root)
            models = root / "models.json"
            data = json.loads(models.read_text(encoding="utf-8"))
            data["models"].append(
                {
                    "name": "ollama-granite4.1:8b",
                    "backend": "ollama",
                    "group": "local",
                    "model": "granite4.1:8b",
                    "base_url": "http://old-host:11434",
                }
            )
            models.write_text(json.dumps(data), encoding="utf-8")
            run_setup(
                root,
                provider="ollama",
                model="granite4.1:8b",
                url="http://new-host:11434",
                skip_verify=True,
                preserve_models=True,
                yes=True,
            )
            entries = [
                item
                for item in json.loads(models.read_text(encoding="utf-8"))["models"]
                if item.get("name") == "ollama-granite4.1:8b"
            ]
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["base_url"], "http://new-host:11434")
