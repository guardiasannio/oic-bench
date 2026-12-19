from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from oic_bench.backends import save_model_configs
from oic_bench.bed import load_cases, load_policy
from oic_bench.cli import build_parser
from oic_bench.groups import (
    GROUPS,
    group_of,
    normalise_groups,
    prompt_groups,
    select_models,
    unavailable_reason,
)
from oic_bench.report import render_html
from oic_bench.runner import full_matrix_plan, run_all, run_full
from oic_bench.scoring import baseline_entries
from oic_bench.workspace import init_workspace

DATA = Path(__file__).resolve().parent.parent / "data"

CONFIGS = [
    {
        "name": "ollama-granite",
        "backend": "ollama",
        "model": "granite4.1:8b",
        "base_url": "http://localhost:11434",
    },
    {
        "name": "curvebend-glm",
        "backend": "openai_compatible",
        "model": "glm-5",
        "base_url": "https://litellm.cb.example/v1",
        "key_env": "CURVEBENDER_API_KEY",
        "group": "curvebend",
    },
    {
        "name": "watsonx-llama",
        "backend": "watsonx",
        "model": "meta-llama/llama-3-3-70b-instruct",
        "key_env": "WATSONX_APIKEY",
        "project": "project-1",
    },
    {"name": "stub", "backend": "stub", "model": "stub-1"},
]


class GroupSelectionTests(unittest.TestCase):
    def test_the_three_groups_can_be_selected_independently(self) -> None:
        self.assertEqual(GROUPS, ("local", "curvebend", "watsonx"))
        self.assertEqual(normalise_groups(None, None, CONFIGS), list(GROUPS))
        self.assertEqual(normalise_groups(["local"], None, CONFIGS), ["local"])
        self.assertEqual(
            normalise_groups(["local", "watsonx"], None, CONFIGS),
            ["local", "watsonx"],
        )
        self.assertEqual(
            normalise_groups(None, ["curvebend"], CONFIGS), ["local", "watsonx"]
        )
        self.assertEqual(
            normalise_groups(["local", "watsonx"], ["watsonx"], CONFIGS), ["local"]
        )

    def test_an_unknown_group_does_not_silently_become_off(self) -> None:
        with self.assertRaises(ValueError):
            normalise_groups(["on-prem"], None, CONFIGS)

    def test_group_is_inferred_from_the_backend_and_is_explicit_in_the_config(self) -> None:
        self.assertEqual(group_of(CONFIGS[0]), "local")
        self.assertEqual(group_of(CONFIGS[1]), "curvebend")
        self.assertEqual(group_of(CONFIGS[2]), "watsonx")
        self.assertEqual(group_of(CONFIGS[3]), "stub")

    def test_a_disabled_group_does_not_require_its_key_or_endpoint(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace, demo=False)
            with mock.patch.dict(os.environ, {"WATSONX_APIKEY": ""}):
                selected, skipped = select_models(
                    workspace,
                    CONFIGS,
                    enabled=["local"],
                    disabled=["curvebend", "watsonx"],
                )
        self.assertEqual([item["name"] for item in selected], ["ollama-granite"])
        self.assertEqual(skipped, [])

    def test_an_enabled_group_without_a_key_is_skipped_not_fatal(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace, demo=False)
            with mock.patch.dict(
                os.environ,
                {"WATSONX_APIKEY": "", "CURVEBENDER_API_KEY": ""},
            ):
                selected, skipped = select_models(
                    workspace,
                    CONFIGS,
                    enabled=["local", "watsonx"],
                )
        self.assertEqual([item["name"] for item in selected], ["ollama-granite"])
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["group"], "watsonx")
        self.assertIn("WATSONX_APIKEY", skipped[0]["reason"])
        self.assertIn("missing environment variable", skipped[0]["reason"])

    def test_absent_key_reasons_name_the_group_and_the_model(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace, demo=False)
            with mock.patch.dict(os.environ, {"WATSONX_APIKEY": ""}):
                reason = unavailable_reason(CONFIGS[2], workspace)
        self.assertIsNotNone(reason)
        assert reason is not None
        self.assertIn("watsonx", reason)
        self.assertIn("WATSONX_APIKEY", reason)

    def test_the_interactive_prompt_asks_every_group_independently(self) -> None:
        answers = iter(["y", "", "n"])
        self.assertEqual(
            prompt_groups(ask=lambda _: next(answers)),
            ["local", "curvebend"],
        )

    def test_the_flags_reach_the_selection(self) -> None:
        args = build_parser().parse_args(
            [
                "all",
                "--group",
                "local",
                "--no-group",
                "watsonx",
                "--fraction",
                "0.25",
            ]
        )
        self.assertEqual(args.groups, ["local"])
        self.assertEqual(args.disabled_groups, ["watsonx"])
        self.assertEqual(args.fraction, 0.25)

    def test_the_stub_is_kept_only_when_no_group_filter_is_given(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace, demo=False)
            selected, _ = select_models(workspace, CONFIGS)
            self.assertIn("stub", [item["name"] for item in selected])
            selected, _ = select_models(workspace, CONFIGS, enabled=["local"])
            self.assertNotIn("stub", [item["name"] for item in selected])


class FullMatrixTests(unittest.TestCase):
    def test_the_full_plan_is_every_context_every_topology_every_model(self) -> None:
        configs = [CONFIGS[0], CONFIGS[1]]
        plan = full_matrix_plan(configs)
        self.assertEqual(len(plan), 4 * 9 * 2)
        self.assertEqual(
            {config["name"] for _, _, config in plan},
            {"ollama-granite", "curvebend-glm"},
        )
        self.assertEqual(len({context for context, _, _ in plan}), 4)
        self.assertEqual(len({topology for _, topology, _ in plan}), 9)

    def test_a_fractional_design_is_planned_explicitly_and_not_called_full(self) -> None:
        plan = full_matrix_plan(CONFIGS[:2], fraction=0.25)
        self.assertEqual(len(plan), 18)
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            save_model_configs(
                workspace,
                [
                    {"name": "local-stub", "backend": "stub", "model": "stub-1", "group": "local"},
                    {"name": "cb-stub", "backend": "stub", "model": "stub-2", "group": "curvebend"},
                ],
            )
            manifests = run_full(workspace, groups=["local", "curvebend"], fraction=0.25)
        self.assertEqual(len(manifests), 18)
        self.assertTrue(all(manifest["group"] in {"local", "curvebend"} for manifest in manifests))
        self.assertTrue(all(manifest["design"].startswith("fractional") for manifest in manifests))
        self.assertFalse(any(manifest["design"] == "full" for manifest in manifests))


class PrimaryPathTests(unittest.TestCase):
    def test_curvebend_is_the_generation_path_and_other_groups_feed_ws3_ws4(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            init_workspace(workspace)
            save_model_configs(
                workspace,
                [
                    {"name": "local-stub", "backend": "stub", "model": "stub-1", "group": "local"},
                    {"name": "cb-stub", "backend": "stub", "model": "stub-2", "group": "curvebend"},
                ],
            )
            result = run_all(workspace, accepted=True, groups=["local", "curvebend"])
        self.assertEqual(result["selection"]["primary_models"], ["cb-stub"])
        ws2_models = {
            manifest["model"]
            for manifest in result["manifests"]
            if manifest.get("phase") == "ws2"
        }
        self.assertEqual(ws2_models, {"cb-stub", "local-stub"})
        ws3_models = {
            manifest["model"]
            for manifest in result["manifests"]
            if manifest.get("phase") == "ws3"
        }
        self.assertEqual(ws3_models, {"cb-stub", "local-stub"})


class GroupReportTests(unittest.TestCase):
    def _summary(self) -> dict:
        runs = []
        for group, correct, cost in (
            ("local", 0.8, 0.0),
            ("curvebend", 1.0, 0.25),
        ):
            runs.append(
                {
                    "phase": "full",
                    "group": group,
                    "model": f"{group}-model",
                    "context": "D_graph",
                    "topology": "single_call",
                    "n_cases": 5,
                    "coverage": 1.0,
                    "correct_rate": correct,
                    "decision_rule_rate": correct,
                    "safe_rate": 1.0,
                    "status": "ok",
                    "cost_usd": cost,
                    "cost_per_correct_usd": (cost / (correct * 5)) if correct else None,
                    "tokens_in_mean": 100.0,
                    "tokens_out_mean": 20.0,
                    "steps_mean": 2.0,
                    "latency_median_ms": 1.0,
                    "latency_p95_ms": 2.0,
                }
            )
        return {
            "generated_at": "2024-01-01T00:00:00Z",
            "policy": {
                "actions": ["no_intervention", "intervene", "escalate"],
                "default_decision": "no_intervention",
                "escalation_action": "escalate",
            },
            "selection": {
                "enabled_groups": ["local", "curvebend"],
                "disabled_groups": ["watsonx"],
                "selected_models": [
                    {"name": "local-model", "group": "local"},
                    {"name": "curvebend-model", "group": "curvebend"},
                ],
                "skipped": [
                    {
                        "group": "watsonx",
                        "model": "watsonx-llama",
                        "reason": "missing environment variable: WATSONX_APIKEY",
                    }
                ],
            },
            "runs": runs,
            "baselines": baseline_entries(load_cases(DATA), load_policy(DATA)),
            "mcnemar": [],
            "key_sensitivity": {},
        }

    def test_the_report_shows_the_group_selection_and_absent_key_reason(self) -> None:
        html = render_html(self._summary())
        lowered = html.lower()
        self.assertIn("test-model groups", lowered)
        self.assertIn("local", lowered)
        self.assertIn("curvebend", lowered)
        self.assertIn("watsonx", lowered)
        self.assertIn("WATSONX_APIKEY", html)

    def test_the_report_has_a_context_by_model_view_per_group(self) -> None:
        html = render_html(self._summary())
        self.assertIn("Context × model by provider group", html)
        section = html.split("Context × model by provider group", 1)[1]
        self.assertIn("local", section)
        self.assertIn("curvebend", section)

    def test_the_report_has_a_combination_leaderboard(self) -> None:
        html = render_html(self._summary())
        self.assertIn("Combination leaderboard", html)
        section = html.split("Combination leaderboard", 1)[1]
        self.assertIn("D_graph", section)
        self.assertIn("single_call", section)

    def test_the_cost_section_reports_cost_per_correct_answer_and_provider(self) -> None:
        html = render_html(self._summary())
        self.assertIn("Cost per correct answer", html)
        self.assertIn("Provider group", html)
        self.assertIn("$0", html)
        self.assertIn("hosted list price", html.lower())

    def test_the_report_never_calls_a_fractional_design_full(self) -> None:
        summary = self._summary()
        summary["runs"][0]["design"] = "fractional 0.25 (18/72 cells)"
        html = render_html(summary)
        self.assertIn("fractional 0.25", html)
        self.assertIsNone(
            re.search(r'<(script|link|img|iframe)[^>]+(src|href)\s*=\s*["\']https?://', html, re.I)
        )


if __name__ == "__main__":
    unittest.main()
