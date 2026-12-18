from __future__ import annotations

import unittest
from pathlib import Path

from oic_bench.asof import eligible_records
from oic_bench.bed import answer_key, load_cases, load_policy, validate_bed
from oic_bench.representations import build_representation
from oic_bench.runner import _ws4_configs
from oic_bench.topologies import RUNNERS, TOPOLOGIES

DATA = Path(__file__).resolve().parent.parent / "examples" / "use-cases" / "physical-ai"


class PhysicalAIUseCaseTests(unittest.TestCase):
    def test_bed_validates(self) -> None:
        result = validate_bed(DATA)
        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["case_count"], 7)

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

    def test_the_ecn_plant_restriction_escalates(self) -> None:
        cases = {case["id"]: case for case in load_cases(DATA)}
        policy = load_policy(DATA)
        case_id = "pa-007-ecn-plant-restriction"
        self.assertIn(case_id, cases)
        entry = answer_key(list(cases.values()), policy)["cases"][case_id]
        self.assertEqual(entry["decision"], "escalate")
        self.assertEqual(entry["rule"], "R-ECN-RESTRICTION")
        self.assertTrue(entry["agrees"])
        self.assertEqual(entry["blind_decision"], "escalate")
        self.assertEqual(entry["blind_rule"], "R-ECN-RESTRICTION")

        rules = {rule["id"]: rule for rule in policy["rules"]}
        self.assertIn("R-ECN-RESTRICTION", rules)
        rule = rules["R-ECN-RESTRICTION"]
        self.assertEqual(rule["decision"], "escalate")
        self.assertGreater(rule["priority"], 60)
        self.assertLess(rule["priority"], 70)
        condition = rule["when"]["metric_below"]
        self.assertEqual(condition["kind"], "ecn_notice")
        self.assertEqual(float(condition["threshold"]), 1.0)
        self.assertNotIn("ecn_notice", policy["required_kinds"])

    def test_the_missing_process_flow_escalates(self) -> None:
        cases = {case["id"]: case for case in load_cases(DATA)}
        key = answer_key(list(cases.values()), load_policy(DATA))["cases"]
        entry = key["pa-002-no-process-flow"]
        self.assertEqual(entry["decision"], "escalate")
        self.assertEqual(entry["rule"], "R-MISSING")
        self.assertIn("process_flow", entry["features"]["missing"])

    def test_the_two_engines_agree_on_a_metric_field_and_the_latest_record(self) -> None:
        policy = {
            "actions": ["substitute", "reject", "escalate"],
            "escalation_action": "escalate",
            "default_decision": "escalate",
            "required_kinds": ["erp"],
            "freshness_hours": {"erp": 24},
            "rules": [
                {
                    "id": "R-COMPATIBLE",
                    "priority": 1,
                    "when": {
                        "metric_above": {
                            "kind": "erp",
                            "field": "compatibility",
                            "threshold": 0.5,
                        }
                    },
                    "decision": "substitute",
                }
            ],
        }
        case = {
            "id": "metric-case",
            "decision_at": "2026-03-10T08:00:00Z",
            "question": "May we substitute?",
            "records": [
                {
                    "id": "old",
                    "kind": "erp",
                    "acquired_at": "2026-03-10T05:00:00Z",
                    "payload": {"value": 0.0, "compatibility": 0.9},
                },
                {
                    "id": "new",
                    "kind": "erp",
                    "acquired_at": "2026-03-10T07:00:00Z",
                    "payload": {"value": 0.0, "compatibility": 0.1},
                },
            ],
        }
        key = answer_key([case], policy)
        self.assertEqual(key["agreement_rate"], 1.0)
        self.assertEqual(key["cases"]["metric-case"]["decision"], "escalate")

    def test_wiki_and_graph_keep_the_ecn_note_and_the_selected_rule(self) -> None:
        cases = load_cases(DATA)
        policy = load_policy(DATA)
        case = next(item for item in cases if item["id"] == "pa-007-ecn-plant-restriction")
        records = eligible_records(case["records"], case["decision_at"])
        wiki = build_representation("C_wiki", case, policy, records)
        graph = build_representation("D_graph", case, policy, records)
        self.assertIn("Plant P2 only", wiki.text)
        self.assertIn("selected | true", graph.text)
        self.assertIn("shadowed_by", graph.text)

    def test_ws4_never_invents_model_ids_for_a_real_backend(self) -> None:
        configs = [{"name": "one", "model": "real-model", "backend": "openai_compatible"}]
        resolved, notes = _ws4_configs(configs)
        self.assertEqual([item["model"] for item in resolved], ["real-model"])
        self.assertTrue(any("no size sweep" in note for note in notes))

    def test_ws4_stub_variants_are_labelled(self) -> None:
        configs = [{"name": "stub", "model": "stub-1", "backend": "stub"}]
        resolved, notes = _ws4_configs(configs)
        self.assertEqual(len(resolved), 3)
        self.assertTrue(any("stub variants" in note for note in notes))

    def test_the_nine_topologies_are_registered(self) -> None:
        self.assertEqual(len(TOPOLOGIES), 9)
        for name in TOPOLOGIES:
            self.assertIn(name, RUNNERS)

    def test_the_non_agricultural_actions_are_present(self) -> None:
        policy = load_policy(DATA)
        self.assertEqual(policy["actions"], ["substitute", "reject", "escalate"])
        self.assertEqual(policy["escalation_action"], "escalate")


if __name__ == "__main__":
    unittest.main()
