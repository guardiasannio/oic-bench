"""Pilot/main design profiles: validation, forced labels and report honesty."""

from __future__ import annotations

import argparse
import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import run
from oic_bench.backends import load_model_configs
from oic_bench.bed import answer_key, load_cases, load_policy
from oic_bench.cli import build_parser, cmd_run
from oic_bench.design import DesignRefused, evaluate_design, resolve_design
from oic_bench.report import render_html
from oic_bench.runner import run_all
from oic_bench.util import write_json
from oic_bench.workspace import init_workspace

REQUIRED_TOPOLOGIES = ["single_call", "plan_execute", "verifier"]


def _sign_gold(workspace: Path, status: str = "SIGNED") -> None:
    cases = load_cases(workspace / "data")
    policy = load_policy(workspace / "data")
    key = answer_key(cases, policy)
    write_json(
        workspace / "data" / "gold_key.json",
        {
            "status": status,
            "signed_by": "Dr Test" if status == "SIGNED" else "",
            "cases": {
                str(case["id"]): {
                    "decision": key["cases"][str(case["id"])]["decision"],
                    "rule": key["cases"][str(case["id"])]["rule"],
                }
                for case in cases
            },
        },
    )


def _sign_loss(workspace: Path, status: str = "SIGNED") -> None:
    policy = load_policy(workspace / "data")
    actions = [str(action) for action in policy.get("actions", [])]
    write_json(
        workspace / "data" / "loss_matrix.json",
        {
            "status": status,
            "signed_by": "Dr Test" if status == "SIGNED" else "",
            "actions": actions,
            "costs": {
                actual: {
                    predicted: 0 if actual == predicted else 1 for predicted in actions
                }
                for actual in actions
            },
        },
    )


def _write_model_manifest(workspace: Path) -> None:
    configs = load_model_configs(workspace)
    write_json(
        workspace / "data" / "model_manifest.json",
        {
            "models": [
                {
                    "name": config["name"],
                    "family": "stub",
                    "size": "tiny",
                    "total_parameters": "1",
                    "active_parameters": "1",
                    "checkpoint": "stub",
                    "quantization": {"local": "none"},
                }
                for config in configs
            ]
        },
    )


def _write_protocol(
    workspace: Path,
    *,
    topologies: list[str] | None = None,
    explicit: bool = False,
    fraction: float = 0.1,
    case_count: int | None = None,
) -> None:
    cases = load_cases(workspace / "data")
    write_json(
        workspace / "prereg" / "protocol.json",
        {
            "status": "PRE-REGISTERED",
            "h1": "D_graph changes the correct rate relative to raw records",
            "h2": "Model scale is associated with the context effect",
            "h3": "The best context x topology combination is not the marginal winner",
            "analysis_plan": "Exact McNemar on correct discordant pairs; report intervals.",
            "n_cases": len(cases) if case_count is None else case_count,
            "power_analysis": "Pre-registered N was chosen for 80% power at the pilot effect.",
            "topologies": list(topologies or REQUIRED_TOPOLOGIES),
            "topologies_explicit": explicit,
            "technical_repeats": {"primary": 1, "fraction": fraction},
        },
    )


def _complete_main_workspace(workspace: Path) -> None:
    init_workspace(workspace)
    _sign_gold(workspace)
    _sign_loss(workspace)
    _write_model_manifest(workspace)
    _write_protocol(workspace)


def _report_summary(status: str) -> dict:
    return {
        "generated_at": "2024-01-01T00:00:00Z",
        "policy": {
            "actions": ["no_intervention", "intervene", "escalate"],
            "default_decision": "no_intervention",
            "escalation_action": "escalate",
        },
        "selection": {
            "enabled_groups": ["local"],
            "disabled_groups": ["curvebend", "watsonx"],
            "selected_models": [{"name": "stub", "group": "local"}],
            "skipped": [],
            "design_profile": {
                "profile": "pilot" if status.startswith("pilot") else "main",
                "status": status,
                "forced": status == "main with unmet preconditions",
                "gold_status": "SIGNED" if status == "confirmatory" else "missing",
                "case_count": 5,
                "repeats": 1,
                "repeat_fraction": 0.1,
                "topologies": REQUIRED_TOPOLOGIES,
                "preconditions": [
                    {
                        "id": "case_count",
                        "title": "Declared case count",
                        "required": True,
                        "ok": status == "confirmatory",
                        "detail": "5 independent cases",
                    }
                ],
                "unmet": (
                    [{"id": "case_count", "detail": "five cases is below the main floor"}]
                    if status != "confirmatory"
                    else []
                ),
            },
        },
        "runs": [],
        "baselines": [],
        "mcnemar": [],
        "key_sensitivity": {},
    }


class DesignOptionTests(unittest.TestCase):
    def test_cli_all_accepts_design_and_force_main(self) -> None:
        args = build_parser().parse_args(["all", "--design", "main", "--force-main"])
        self.assertEqual(args.design, "main")
        self.assertTrue(args.force_main)

    def test_run_script_accepts_design_before_asking_for_a_use_case(self) -> None:
        with TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()) as err:
            code = run.main(["--workspace", tmp, "--design", "pilot", "--yes"])
        self.assertEqual(code, 2)
        self.assertIn("missing --description", err.getvalue())


class PilotDesignTests(unittest.TestCase):
    def test_pilot_accepts_a_short_provisional_bed_and_all_nine_topologies(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            result = evaluate_design(workspace, "pilot")
        self.assertEqual(result["status"], "pilot (exploratory)")
        self.assertEqual(result["unmet"], [])
        self.assertEqual(len(result["topologies"]), 9)

    def test_pilot_repeats_stay_between_one_and_five(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            inside = evaluate_design(workspace, "pilot", repeats=5)
            outside = evaluate_design(workspace, "pilot", repeats=6)
        self.assertEqual(inside["unmet"], [])
        self.assertEqual([item["id"] for item in outside["unmet"]], ["technical_repeats"])

    def test_the_gold_coverage_precondition_shows_the_mix_and_the_escalation_floor(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            result = evaluate_design(workspace, "pilot")
        check = next(
            item
            for item in result["preconditions"]
            if item["id"] == "gold_action_coverage"
        )
        self.assertIn("4 trap", check["detail"])
        self.assertIn("4 ordinary", check["detail"])
        self.assertIn("always_escalate", check["detail"])
        self.assertIn("needless escalations", check["detail"].lower())


class MainDesignTests(unittest.TestCase):
    def test_main_refuses_a_provisional_bed_and_lists_every_unmet_item(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            with self.assertRaises(DesignRefused) as caught:
                resolve_design(workspace, "main")
        result = caught.exception.result
        unmet = {item["id"] for item in result["unmet"]}
        advisory = {item["id"] for item in result["advisory"]}
        self.assertIn("case_count", unmet)
        self.assertLessEqual(
            {
                "topologies",
                "technical_repeats",
                "gold_key",
                "loss_matrix",
                "model_manifest",
                "prereg_protocol",
            },
            advisory,
        )

    def test_a_forced_main_run_is_labelled_main_with_unmet_preconditions(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            result = resolve_design(workspace, "main", force=True)
        self.assertTrue(result["forced"])
        self.assertEqual(result["status"], "main with unmet preconditions")

    def test_main_accepts_signed_inputs_and_a_pre_registered_power_analysis(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            result = resolve_design(workspace, "main")
        self.assertEqual(result["status"], "confirmatory")
        self.assertEqual(result["unmet"], [])
        self.assertEqual(
            result["topologies"], ["single_call", "plan_execute", "verifier"]
        )

    def test_main_rejects_a_provisional_gold_key_and_loss_matrix(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            _sign_gold(workspace, status="PROVISIONAL")
            _sign_loss(workspace, status="PROVISIONAL")
            _write_model_manifest(workspace)
            _write_protocol(workspace)
            result = evaluate_design(workspace, "main")
        advisory = {item["id"] for item in result["advisory"]}
        self.assertIn("gold_key", advisory)
        self.assertIn("loss_matrix", advisory)
        self.assertEqual(result["status"], "main study (advisory gaps)")

    def test_main_needs_the_model_manifest_fields(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            write_json(
                workspace / "data" / "model_manifest.json",
                {"models": [{"name": "stub", "family": "stub"}]},
            )
            result = evaluate_design(workspace, "main")
        advisory = {item["id"] for item in result["advisory"]}
        self.assertIn("model_manifest", advisory)

    def test_main_topologies_are_three_or_explicitly_declared(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            _write_protocol(workspace, topologies=["single_call"], explicit=False)
            refused = evaluate_design(workspace, "main")
            _write_protocol(workspace, topologies=["single_call"], explicit=True)
            explicit = evaluate_design(workspace, "main")
        self.assertIn("topologies", {item["id"] for item in refused["advisory"]})
        self.assertNotIn("topologies", {item["id"] for item in explicit["advisory"]})

    def test_main_requires_a_declared_ten_percent_technical_repeat_subset(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            _write_protocol(workspace, fraction=0.5)
            result = evaluate_design(workspace, "main")
        self.assertIn("technical_repeats", {item["id"] for item in result["advisory"]})

    def test_a_200_case_main_study_runs_without_a_signed_key(self) -> None:
        import json as _json

        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            cases_dir = workspace / "data" / "cases"
            base = [
                _json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(cases_dir.glob("*.json"))
            ]
            for path in cases_dir.glob("*.json"):
                path.unlink()
            for index in range(200):
                case = _json.loads(_json.dumps(base[index % len(base)]))
                case["id"] = f"case-main-{index:03d}"
                for offset, record in enumerate(case.get("records", [])):
                    record["id"] = f"{case['id']}-r{offset}"
                (cases_dir / f"{case['id']}.json").write_text(
                    _json.dumps(case, indent=1), encoding="utf-8"
                )
            result = resolve_design(workspace, "main")
        self.assertEqual(result["case_count"], 200)
        self.assertEqual(result["status"], "main study (advisory gaps)")
        self.assertEqual(result["unmet"], [])

    def test_run_all_records_the_profile_and_uses_declared_topologies(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            result = run_all(workspace, accepted=True, design="main")
            selection = (workspace / "results" / "selection.json").read_text(
                encoding="utf-8"
            )
        self.assertEqual(result["design"]["status"], "confirmatory")
        self.assertIn('"design_profile"', selection)
        ws3 = {
            str(manifest["topology"])
            for manifest in result["manifests"]
            if manifest.get("phase") == "ws3"
        }
        technical = [
            manifest.get("technical_repeat_cases")
            for manifest in result["manifests"]
            if manifest.get("phase") == "ws3"
        ]
        self.assertEqual(ws3, set(REQUIRED_TOPOLOGIES))
        self.assertTrue(all(cases for cases in technical))
        self.assertEqual(
            {manifest.get("repeats") for manifest in result["manifests"] if manifest.get("phase") == "ws3"},
            {1},
        )

    def test_a_single_phase_run_uses_the_profile_topologies_and_records_it(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            args = argparse.Namespace(
                workspace=str(workspace),
                groups=None,
                disabled_groups=None,
                fraction=1.0,
                design="main",
                force_main=False,
                repeats=1,
                phase="ws3",
                models=None,
                context="D_graph",
                cap_usd=2.0,
            )
            with redirect_stdout(io.StringIO()) as out:
                code = cmd_run(args)
            selection = json.loads(
                (workspace / "results" / "selection.json").read_text(encoding="utf-8")
            )
            manifests = [
                json.loads(path.read_text(encoding="utf-8"))
                for path in (workspace / "results").glob("ws3-*/manifest.json")
            ]
        self.assertEqual(code, 0)
        self.assertIn("confirmatory", out.getvalue())
        self.assertEqual(selection["design_profile"]["status"], "confirmatory")
        self.assertEqual(
            {str(manifest["topology"]) for manifest in manifests},
            set(REQUIRED_TOPOLOGIES),
        )
        self.assertTrue(
            all(manifest.get("technical_repeat_cases") for manifest in manifests)
        )


class DesignReportTests(unittest.TestCase):
    def test_the_report_shows_the_pilot_checklist_and_sample_limit(self) -> None:
        html = render_html(_report_summary("pilot (exploratory)"))
        self.assertIn("Design profile", html)
        self.assertIn("pilot (exploratory)", html)
        self.assertIn("Sample limit", html)
        self.assertIn("Saturation is not claimed", html)
        self.assertIn("does not claim the confirmatory main design", html)
        self.assertIn("Cost basis", html)
        self.assertIn("Context × model by provider group", html)
        self.assertIn("Combination leaderboard", html)
        self.assertIn("Cost per correct answer", html)

    def test_the_report_never_relabels_unmet_main_as_confirmatory(self) -> None:
        html = render_html(_report_summary("main with unmet preconditions"))
        self.assertIn("main with unmet preconditions", html)
        self.assertIn("must not be quoted as confirmatory", html)
        self.assertNotIn("KEY: SIGNED", html)
        self.assertIn("KEY: PROVISIONAL", html)

    def test_a_confirmatory_report_uses_the_signed_key_label(self) -> None:
        html = render_html(_report_summary("confirmatory"))
        self.assertIn("confirmatory", html)
        self.assertIn("KEY: SIGNED", html)
        self.assertNotIn("KEY: PROVISIONAL", html)
        self.assertIn("not a causal claim", html)
        self.assertIn("No technical-repeat subset was executed", html)

    def test_a_confirmatory_report_counts_the_measured_topologies_and_repeats(self) -> None:
        summary = _report_summary("confirmatory")
        summary["runs"] = [
            {
                "phase": "ws2",
                "model": "stub",
                "context": "A_raw",
                "correct_rate": 0.4,
                "n_cases": 5,
            },
            {
                "phase": "ws2",
                "model": "stub",
                "context": "D_graph",
                "correct_rate": 0.8,
                "n_cases": 5,
            },
            {
                "phase": "ws3",
                "model": "stub",
                "context": "D_graph",
                "topology": "single_call",
                "correct_rate": 0.8,
                "n_cases": 5,
                "technical_repeat_cases": ["case-1"],
            },
        ]
        html = render_html(summary)
        self.assertIn("among the 3 topologies measured", html)
        self.assertIn("not a causal claim beyond the models", html)
        self.assertIn("Technical repeats were executed on 1 case(s) per run", html)


class SignedKeyScoringTests(unittest.TestCase):
    """A main run must score against the signed key, not only name it."""

    def _flip_one_case(self, workspace: Path) -> tuple[str, str]:
        gold_path = workspace / "data" / "gold_key.json"
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        # Flip an escalation case to an action that keeps at least two gold
        # cases per action, so the coverage precondition still passes.
        case_id = next(
            case
            for case, entry in sorted(gold["cases"].items())
            if str(entry.get("decision")) == "escalate"
        )
        flipped = "intervene"
        gold["cases"][case_id] = {"decision": flipped, "rule": "R-EXPERT"}
        gold_path.write_text(json.dumps(gold, indent=2), encoding="utf-8")
        return case_id, flipped

    def test_a_main_run_scores_against_the_signed_key(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            case_id, flipped = self._flip_one_case(workspace)
            result = run_all(workspace, accepted=True, design="main")
            scored = [
                manifest
                for manifest in result["manifests"]
                if manifest.get("phase") != "ws1"
            ]
            self.assertTrue(scored)
            self.assertEqual(
                {str(manifest.get("key_source")) for manifest in scored},
                {"signed"},
            )
            run_dir = workspace / "results" / str(scored[0]["run_id"])
            with (run_dir / "cases.csv").open(encoding="utf-8") as handle:
                rows = {
                    str(row["case_id"]): row for row in csv.DictReader(handle)
                }
            self.assertEqual(rows[case_id]["gold_decision"], flipped)
            self.assertEqual(rows[case_id]["gold_rule"], "R-EXPERT")
            summary = result["summary"]
            self.assertEqual(summary["key_status"], "SIGNED")
            html = Path(result["report"]).read_text(encoding="utf-8")
        self.assertIn("KEY: SIGNED", html)
        self.assertNotIn("KEY: PROVISIONAL", html)

    def test_a_pilot_run_keeps_the_engine_key_by_design(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _complete_main_workspace(workspace)
            case_id, _ = self._flip_one_case(workspace)
            result = evaluate_design(workspace, "pilot")
        self.assertEqual(result["key_source"], "engine-PROVISIONAL")
        self.assertNotEqual(result["key_status"], "SIGNED")

    def test_the_report_badge_follows_the_key_the_runs_used(self) -> None:
        summary = _report_summary("confirmatory")
        summary["runs"] = [
            {
                "phase": "ws3",
                "model": "stub",
                "context": "D_graph",
                "topology": "single_call",
                "correct_rate": 0.8,
                "n_cases": 5,
                "key_source": "engine-PROVISIONAL",
                "key_status": "PROVISIONAL",
            }
        ]
        html = render_html(summary)
        self.assertIn("KEY: PROVISIONAL", html)
        self.assertNotIn("KEY: SIGNED", html)
        self.assertIn("does not qualify as confirmatory", html)


if __name__ == "__main__":
    unittest.main()
