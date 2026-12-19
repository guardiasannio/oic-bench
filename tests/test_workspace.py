from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from oic_bench.prereg import write_prereg
from oic_bench.report import render_html
from oic_bench.scoring import baseline_entries
from oic_bench.bed import load_cases, load_policy, validate_policy
from oic_bench.util import write_json
from oic_bench.runner import run_ws1
from oic_bench.workspace import bed_build, bed_test, init_workspace

DATA = Path(__file__).resolve().parent.parent / "data"


class WorkspaceTests(unittest.TestCase):
    def test_init_scaffolds_a_workspace(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            self.assertTrue((workspace / "data" / "policy.json").is_file())
            self.assertEqual(len(list((workspace / "data" / "cases").glob("*.json"))), 8)
            self.assertTrue((workspace / "results").is_dir())
            self.assertTrue((workspace / "reports").is_dir())
            self.assertTrue((workspace / "prereg").is_dir())
            self.assertTrue((workspace / ".env.example").is_file())
            self.assertTrue((workspace / "models.json").is_file())

    def test_init_without_demo_leaves_the_bed_empty(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace, demo=False)
            self.assertFalse((workspace / "data" / "policy.json").exists())
            self.assertEqual(list((workspace / "data" / "cases").glob("*.json")), [])

    def test_policy_validation_rejects_unknown_conditions(self) -> None:
        policy = {
            "actions": ["substitute", "escalate"],
            "rules": [
                {"id": "R1", "decision": "substitute", "when": {"unknown_key": True}},
            ],
        }
        problems = validate_policy(policy)
        self.assertTrue(any("unsupported condition" in problem for problem in problems))

    def test_ws1_writes_its_own_manifest(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            manifest = run_ws1(workspace)
            self.assertEqual(manifest["phase"], "ws1")
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["case_count"], 8)
            self.assertGreaterEqual(manifest["checks_passed"], 1)
            run_dir = workspace / "results" / manifest["run_id"]
            self.assertTrue((run_dir / "manifest.json").is_file())
            self.assertTrue((run_dir / "bed.csv").is_file())

    def test_bed_build_and_self_test(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            build = bed_build(workspace)
            self.assertTrue(build["ok"])
            self.assertEqual(build["key_status"], "PROVISIONAL")
            self.assertEqual(build["cases"], 8)
            test = bed_test(workspace)
            self.assertTrue(test["ok"], test["problems"])
            self.assertGreaterEqual(test["total"], 20)
            self.assertTrue((workspace / "data" / "derived" / "answer_key.json").is_file())


class PreregTests(unittest.TestCase):
    def test_prereg_is_pre_registered_before_runs(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            record = write_prereg(workspace, "ws2", "h", "e", "correct")
            self.assertEqual(record["status"], "PRE-REGISTERED")
            self.assertTrue((workspace / "prereg" / "ws2.json").is_file())

    def test_prereg_is_exploratory_after_runs(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            run_dir = workspace / "results" / "fake"
            run_dir.mkdir()
            write_json(run_dir / "manifest.json", {"phase": "ws2"})
            record = write_prereg(workspace, "ws2", "h", "e", "correct")
            self.assertEqual(record["status"], "EXPLORATORY")


class ReportTests(unittest.TestCase):
    def test_report_is_self_contained_and_says_the_required_things(self) -> None:
        cases = load_cases(DATA)
        policy = load_policy(DATA)
        summary = {
            "generated_at": "2024-01-01T00:00:00Z",
            "runs": [],
            "baselines": baseline_entries(cases, policy),
            "mcnemar": [],
            "key_sensitivity": {},
        }
        html = render_html(summary)
        self.assertIn("Executive brief", html)
        lowered = html.lower()
        for needle in ("provisional", "circular", "safe", "robustness"):
            self.assertIn(needle, lowered)
        self.assertIsNone(
            re.search(r'<(script|link|img|iframe)[^>]+(src|href)\s*=\s*["\']https?://', html, re.I)
        )
        self.assertIn("not measured", lowered)

    def test_a_full_matrix_run_renders_the_ws3_topology_section_and_cost(self) -> None:
        summary = {
            "generated_at": "2024-01-01T00:00:00Z",
            "policy": {
                "actions": ["no_intervention", "intervene", "escalate"],
                "default_decision": "no_intervention",
                "escalation_action": "escalate",
            },
            "runs": [
                {
                    "phase": "full",
                    "model": "stub",
                    "context": "D_graph",
                    "topology": "react",
                    "n_cases": 5,
                    "coverage": 1.0,
                    "correct_rate": 0.8,
                    "decision_rule_rate": 0.6,
                    "safe_rate": 1.0,
                    "status": "ok",
                    "cost_usd": 0.0,
                    "tokens_in_mean": 100.0,
                    "tokens_out_mean": 20.0,
                    "steps_mean": 2.0,
                    "latency_median_ms": 1.0,
                    "latency_p95_ms": 2.0,
                }
            ],
            "baselines": baseline_entries(load_cases(DATA), load_policy(DATA)),
            "mcnemar": [],
            "key_sensitivity": {},
        }
        html = render_html(summary)
        self.assertNotIn("No WS3 runs were found", html)
        self.assertIn("Topology is a second, smaller lever", html)
        cost_section = html.split("Cost and latency", 1)[1].split("Paired comparison", 1)[0]
        self.assertIn("react", cost_section)
        self.assertIn("D_graph", cost_section)
        self.assertIn('value="full"', html)


if __name__ == "__main__":
    unittest.main()
