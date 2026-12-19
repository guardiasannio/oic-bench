from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from oic_bench.bed import bed_fingerprint, load_cases, load_policy
from oic_bench.scoring import summarize
from oic_bench.workspace import init_workspace

FIELDS = [
    "case_id",
    "decision",
    "rule",
    "gold_decision",
    "gold_rule",
    "correct",
    "decision_rule",
    "safe",
    "tokens_in",
    "tokens_out",
    "latency_ms",
    "model_calls",
    "error",
]


def _write_run(results: Path, run_id: str, bed_hash: str, cases: list[dict]) -> None:
    run_dir = results / run_id
    run_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "phase": "ws2",
        "model": "stub",
        "model_id": "stub",
        "backend": "stub",
        "group": "local",
        "design": "pilot",
        "context": "A_raw",
        "topology": "single_call",
        "status": "ok",
        "case_count": len(cases),
        "cost_usd": 0.0,
        "bed_hash": bed_hash,
        "actions": ["no_intervention", "intervene", "escalate"],
        "escalation_action": "escalate",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with open(run_dir / "cases.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "case_id": case["id"],
                    "decision": "no_intervention",
                    "rule": "R-NO-ACTION",
                    "gold_decision": "no_intervention",
                    "gold_rule": "R-NO-ACTION",
                    "correct": 1,
                    "decision_rule": 1,
                    "safe": 1,
                    "tokens_in": 10,
                    "tokens_out": 5,
                    "latency_ms": 1,
                    "model_calls": 1,
                    "error": "",
                }
            )


class SummarizeBedFilterTests(unittest.TestCase):
    def test_a_run_from_another_bed_is_excluded_from_the_scores(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            cases = load_cases(workspace / "data")
            policy = load_policy(workspace / "data")
            current = bed_fingerprint(cases, policy)
            results = workspace / "results"
            _write_run(results, "old-bed", "old-hash", cases)
            _write_run(results, "current-bed", current, cases)

            summary = summarize(workspace)
            self.assertEqual(len(summary["runs"]), 1)
            self.assertEqual(summary["runs"][0]["run_id"], "current-bed")
            self.assertEqual(len(summary["excluded_runs"]), 1)
            self.assertEqual(summary["excluded_runs"][0]["run_id"], "old-bed")
            self.assertLessEqual(summary["runs"][0]["coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
