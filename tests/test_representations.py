from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from oic_bench.asof import eligible_records
from oic_bench.bed import load_cases, load_policy
from oic_bench.representations import (
    REPRESENTATIONS,
    TOKEN_BUDGET,
    build_all,
    build_representation,
)

DATA = Path(__file__).resolve().parent.parent / "data"


class RepresentationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cases = load_cases(DATA)
        self.policy = load_policy(DATA)
        self.by_id = {case["id"]: case for case in self.cases}

    def _views(self, case_id: str):
        case = self.by_id[case_id]
        visible = eligible_records(case["records"], case["decision_at"])
        return case, visible, build_all(case, self.policy, visible)

    def test_all_four_representations_exist(self) -> None:
        _, _, views = self._views("case_clean_dry")
        self.assertEqual(set(views), set(REPRESENTATIONS))

    def test_all_views_stay_within_budget(self) -> None:
        for case in self.cases:
            visible = eligible_records(case["records"], case["decision_at"])
            for name, view in build_all(case, self.policy, visible).items():
                self.assertLessEqual(view.token_estimate, TOKEN_BUDGET, f"{case['id']}:{name}")
                self.assertFalse(view.truncated, f"{case['id']}:{name}")

    def test_raw_has_no_source_ids_or_timestamps(self) -> None:
        case, _, views = self._views("case_clean_dry")
        raw = views["A_raw"].text
        for record in case["records"]:
            self.assertNotIn(record["id"], raw)
        self.assertNotIn("2024-", raw)

    def test_curated_has_ids_and_provenance(self) -> None:
        _, _, views = self._views("case_missing_soil_moisture")
        curated = views["B_curated"].text
        self.assertIn("rec-wf-a", curated)
        self.assertIn("missing required source: soil_moisture", curated)

    def test_wiki_is_synthesized_and_mentions_sources(self) -> None:
        _, _, views = self._views("case_conflicting_yield")
        wiki = views["C_wiki"].text
        self.assertIn("Synthesized brief", wiki)
        self.assertIn("source", wiki)
        self.assertIn("conflict in yield_forecast", wiki)

    def test_graph_has_rule_nodes_by_default(self) -> None:
        _, _, views = self._views("case_clean_dry")
        graph = views["D_graph"].text
        self.assertIn("rule:R-IRRIGATE-DRY", graph)
        self.assertIn("applies", graph)

    def test_graph_ablation_removes_rule_nodes(self) -> None:
        case, visible, _ = self._views("case_clean_dry")
        graph = build_representation(
            "D_graph", case, self.policy, visible, include_rule_nodes=False
        )
        self.assertNotIn("rule:", graph.text)

    def test_curated_rules_ablation_appends_policy(self) -> None:
        case, visible, _ = self._views("case_clean_dry")
        curated = build_representation(
            "B_curated", case, self.policy, visible, include_rules_in_curated=True
        )
        self.assertIn("Policy rules appended", curated.text)
        self.assertIn("R-IRRIGATE-DRY", curated.text)

    def test_truncation_is_declared(self) -> None:
        case, visible, _ = self._views("case_clean_dry")
        with mock.patch("oic_bench.representations.MAX_CHARS", 40), mock.patch(
            "oic_bench.representations.TRUNCATION_MARKER", "\n[TRUNCATED]"
        ):
            view = build_representation("B_curated", case, self.policy, visible)
        self.assertTrue(view.truncated)
        self.assertIn("TRUNCATED", view.text)
        self.assertLessEqual(len(view.text), 40)

    def test_hypothetical_marker_is_visible_in_every_view(self) -> None:
        _, _, views = self._views("case_hypothetical")
        for name, view in views.items():
            self.assertIn("hypothetical", view.text.lower(), name)

    def test_included_ids_are_a_subset_of_visible_ids(self) -> None:
        for case in self.cases:
            visible = eligible_records(case["records"], case["decision_at"])
            visible_ids = {record["id"] for record in visible}
            for name, view in build_all(case, self.policy, visible).items():
                self.assertTrue(set(view.included_record_ids) <= visible_ids, f"{case['id']}:{name}")


if __name__ == "__main__":
    unittest.main()
