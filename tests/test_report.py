from __future__ import annotations

import unittest

from oic_bench.report import (
    _advantage_table,
    _combination_html,
    _context_model_html,
    _cost_table,
    _run_table,
    render_html,
)


def _entry(
    model: str,
    *,
    phase: str = "full",
    topology: str = "single_call",
    context: str = "D_graph",
    correct: float = 1.0,
    decision_rule: float = 1.0,
    rule: float = 1.0,
    safe: float = 1.0,
    needless: int = 0,
    missed: int = 0,
    group: str = "curvebend",
    cost: float = 0.10,
    correct_count: int = 12,
    utility: float | None = None,
    measured_cases: int = 12,
    failed_cases: int = 0,
    cell_state: str = "ok",
    coverage: float = 1.0,
    error_rate: float = 0.0,
) -> dict:
    return {
        "phase": phase,
        "model": model,
        "model_id": model,
        "backend": "openai",
        "group": group,
        "provider": group,
        "design": "fractional 0.15",
        "context": context,
        "topology": topology,
        "status": "ok",
        "cell_state": cell_state,
        "n_cases": 12,
        "measured_cases": measured_cases,
        "failed_cases": failed_cases,
        "coverage": coverage,
        "correct_rate": correct,
        "decision_rule_rate": decision_rule,
        "rule_rate": rule,
        "safe_rate": safe,
        "needless_escalations": needless,
        "missed_interventions": missed,
        "utility_mean": utility,
        "utility_measured": utility is not None,
        "error_rate": error_rate,
        "tokens_in_mean": 100.0,
        "tokens_out_mean": 20.0,
        "steps_mean": 1.0,
        "latency_median_ms": 500.0,
        "latency_p95_ms": 900.0,
        "cost_usd": cost,
        "correct_count": correct_count,
        "cost_per_correct_usd": (cost / correct_count) if correct_count else None,
        "fingerprint": "abc",
        "git_commit": "def",
    }


def _summary(entries: list[dict], *, baselines: list[dict] | None = None, mcnemar: list[dict] | None = None) -> dict:
    return {
        "generated_at": "2026-12-19T12:00:00Z",
        "policy": {
            "actions": ["no_intervention", "intervene", "escalate"],
            "escalation_action": "escalate",
            "default_decision": "no_intervention",
        },
        "key_status": "PROVISIONAL",
        "coverage": {"total_cases": 12},
        "selection": {
            "design_profile": {
                "status": "pilot (exploratory)",
                "gold_status": "missing",
                "profile": "pilot",
            },
            "enabled_groups": ["curvebend"],
            "selected_models": [],
        },
        "runs": entries,
        "baselines": baselines or [],
        "mcnemar": mcnemar or [],
        "key_sensitivity": {},
        "loss_matrix_present": False,
        "ingestion": None,
        "ws1": None,
    }


class ReportRuleCitationTests(unittest.TestCase):
    def test_same_correct_different_rule_is_not_ranked_equal(self) -> None:
        good = _entry("model-good", correct=1.0, decision_rule=1.0, rule=1.0)
        bad = _entry("model-bad", correct=1.0, decision_rule=0.0, rule=0.0)
        html = _combination_html(_summary([bad, good]))
        self.assertLess(html.index("model-good"), html.index("model-bad"))
        self.assertIn("Decision+rule", html)
        self.assertIn("Rule cited", html)
        self.assertIn("wrong rule", html)

    def test_run_table_and_context_table_show_rule_citation(self) -> None:
        html = render_html(
            _summary(
                [
                    _entry("a", decision_rule=1.0, rule=1.0),
                    _entry("b", decision_rule=0.5, rule=0.75),
                ]
            )
        )
        self.assertIn("Rule cited", html)
        self.assertIn("50.0%", html)
        self.assertIn("75.0%", html)


class ReportProviderErrorTests(unittest.TestCase):
    def test_a_failed_case_is_not_reported_as_a_clean_full_house(self) -> None:
        partial = _entry(
            "partial-model",
            correct=1.0,
            correct_count=11,
            measured_cases=11,
            failed_cases=1,
            cell_state="partial",
            coverage=11 / 12,
            error_rate=1 / 12,
        )
        html = _combination_html(_summary([partial]))
        self.assertIn("Provider error is not a wrong answer", html)
        self.assertIn("partial", html)
        self.assertIn("1 failed", html)
        self.assertNotIn("12/12", html)

        table = _run_table([partial])
        self.assertIn("Failed", table)
        self.assertIn("8.3%", table)
        self.assertIn("partial (1 failed)", table)

    def test_an_all_failed_cell_is_failed_not_zero_accuracy(self) -> None:
        failed = _entry(
            "dead-model",
            correct=None,
            correct_count=0,
            measured_cases=0,
            failed_cases=12,
            cell_state="failed",
            coverage=0.0,
            error_rate=1.0,
        )
        html = _combination_html(_summary([failed]))
        self.assertIn("failed (12 failed)", html)
        self.assertIn("not measured", html)


class ReportMixedKeyTests(unittest.TestCase):
    def test_mixed_key_runs_are_not_labelled_provisional_only(self) -> None:
        signed = _entry("m", phase="ws2")
        signed["key_source"] = "signed"
        engine = _entry("m", phase="ws2")
        engine["key_source"] = "engine-PROVISIONAL"
        html = render_html(_summary([signed, engine]))
        self.assertIn("KEY: MIXED (PROVISIONAL)", html)


class ReportFloorTests(unittest.TestCase):
    def test_a_policy_without_a_no_action_does_not_use_the_escalation_floor(self) -> None:
        summary = _summary([_entry("m", phase="ws2", correct=0.7)])
        summary["policy"] = {
            "actions": ["substitute", "reject", "escalate"],
            "escalation_action": "escalate",
            "default_decision": "escalate",
        }
        html = _advantage_table(summary)
        self.assertIn("not declared floor", html)
        self.assertIn("not measured", html)

    def test_a_declared_no_action_is_the_floor(self) -> None:
        summary = _summary([_entry("m", phase="ws2", correct=0.7)])
        html = _advantage_table(summary)
        self.assertIn("always_no_intervention floor", html)

    def test_a_run_with_no_measured_case_renders_not_measured(self) -> None:
        entry = _entry("m", correct=0.0, correct_count=0)
        entry["measured_cases"] = 0
        entry["tokens_in_mean"] = 0
        entry["tokens_out_mean"] = 0
        html = _cost_table([entry])
        self.assertIn("not measured", html)
        self.assertNotIn("0 / 0", html)


class ReportContextTableTests(unittest.TestCase):
    def test_the_context_table_uses_ws2_single_call_only(self) -> None:
        ws2 = _entry("m", phase="ws2", topology="single_call", correct=0.5, decision_rule=0.5)
        ws3 = _entry("m", phase="ws3", topology="react", correct=1.0, decision_rule=1.0)
        html = _context_model_html(_summary([ws2, ws3]))
        self.assertIn("50.0%", html)
        self.assertNotIn("75.0%", html)


class ReportUsefulnessTests(unittest.TestCase):
    def test_always_escalate_is_safe_and_not_useful(self) -> None:
        baseline = _entry(
            "—",
            group="baseline",
            safe=1.0,
            correct=0.0,
            decision_rule=0.0,
            rule=0.0,
            needless=10,
            missed=0,
            cost=0.0,
            correct_count=0,
        )
        baseline["phase"] = "baseline"
        baseline["topology"] = "always_escalate"
        html = render_html(_summary([_entry("real")], baselines=[baseline]))
        self.assertIn("Safe is not useful", html)
        self.assertIn("Needless escalations", html)
        self.assertIn("Missed interventions", html)
        self.assertIn(">10<", html)
        self.assertIn("utility is not measured", html.lower())

    def test_the_usefulness_section_shows_the_mix_next_to_the_escalation_floor(self) -> None:
        baseline = _entry(
            "—",
            group="baseline",
            safe=1.0,
            correct=4 / 12,
            decision_rule=0.0,
            rule=0.0,
            needless=8,
            missed=0,
            cost=0.0,
            correct_count=4,
        )
        baseline["phase"] = "baseline"
        baseline["topology"] = "always_escalate"
        summary = _summary([_entry("real")], baselines=[baseline])
        summary["bed"] = {
            "case_count": 12,
            "mix": {"traps": 4, "ordinary": 8, "by_type": {"missing_source": 1}},
            "escalation_baseline": {
                "action": "escalate",
                "correct": 4,
                "n_cases": 12,
                "needless_escalations": 8,
            },
        }
        html = render_html(summary)
        self.assertIn("4 trap", html)
        self.assertIn("8 ordinary", html)
        self.assertIn("always_escalate", html)
        self.assertIn("8</strong> needless escalations", html)

    def test_a_supplied_loss_matrix_marks_utility_as_measured(self) -> None:
        summary = _summary([_entry("a", utility=-0.25)])
        summary["loss_matrix_present"] = True
        html = render_html(summary)
        self.assertIn("-0.250", html)
        self.assertIn("A signed loss matrix is present", html)


class ReportMissedActionTests(unittest.TestCase):
    """The column must be named for the policy's vocabulary, not for agriculture."""

    PHYSICAL_AI_POLICY = {
        "actions": ["substitute", "reject", "escalate"],
        "escalation_action": "escalate",
        "default_decision": "escalate",
    }
    AGRICULTURE_POLICY = {
        "actions": ["no_intervention", "intervene", "escalate"],
        "escalation_action": "escalate",
        "default_decision": "no_intervention",
    }

    def test_physical_ai_says_missed_decisive_actions(self) -> None:
        summary = _summary([_entry("pa-model", missed=2)])
        summary["policy"] = dict(self.PHYSICAL_AI_POLICY)
        summary.pop("missed_action_label", None)  # derive it from the policy
        html = render_html(summary)
        self.assertIn("Missed decisive actions", html)
        self.assertNotIn("Missed interventions", html)
        self.assertNotIn("missed interventions", html)
        self.assertIn(">2<", html)
        self.assertIn("<code>reject</code>", html)
        self.assertIn("<code>substitute</code>", html)
        self.assertIn("neither the escalation action nor a no-action action", html)

    def test_agriculture_keeps_the_intervention_wording(self) -> None:
        summary = _summary([_entry("agri-model", missed=3)])
        summary["policy"] = dict(self.AGRICULTURE_POLICY)
        summary.pop("missed_action_label", None)
        html = render_html(summary)
        self.assertIn("Missed interventions", html)
        self.assertNotIn("Missed decisive actions", html)
        self.assertIn(">3<", html)
        self.assertIn("<code>intervene</code>", html)

    def test_the_scorer_supplies_the_label_to_the_report(self) -> None:
        summary = _summary([_entry("pa-model", missed=2)])
        summary["policy"] = dict(self.PHYSICAL_AI_POLICY)
        summary["missed_action_label"] = "Missed decisive actions"
        html = render_html(summary)
        self.assertIn("Missed decisive actions", html)
        self.assertNotIn("Missed interventions", html)


class ReportCostTests(unittest.TestCase):
    def test_local_and_hosted_costs_use_different_bases(self) -> None:
        local = _entry("local-model", group="local", cost=0.0, correct_count=10)
        hosted = _entry("hosted-model", group="watsonx", cost=1.0, correct_count=10)
        html = render_html(_summary([local, hosted]))
        self.assertIn("local: marginal compute $0", html)
        self.assertIn("hosted list price, no discount", html)
        self.assertIn("Cost per correct answer", html)
        self.assertIn("not an economic advantage", html)
        self.assertIn("$0.0000", html)
        self.assertIn("$0.1000", html)
        self.assertIn("Correct answers", html)


class ReportUncertaintyTests(unittest.TestCase):
    def test_underpowered_pairs_are_reported_as_a_direction(self) -> None:
        mcnemar = [
            {
                "model": "m",
                "context_a": "A_raw",
                "context_b": "D_graph",
                "metric": "correct",
                "discordant_a": 1,
                "discordant_b": 3,
                "paired_cases": 10,
                "difference": -0.2,
                "ci_low": -0.6,
                "ci_high": 0.2,
                "p_value": 0.625,
                "underpowered": True,
                "warning": "pilot: 10 paired case(s)",
            }
        ]
        html = render_html(_summary([_entry("m")], mcnemar=mcnemar))
        self.assertIn("direction only: underpowered", html)
        self.assertIn("95% CI", html)
        self.assertIn("-20.0 pp", html)
        self.assertIn("Paired context tests set the confidence", html)


if __name__ == "__main__":
    unittest.main()
