from __future__ import annotations

import unittest

from oic_bench.stats import mcnemar_exact, paired_discordance


class McNemarTests(unittest.TestCase):
    def test_no_discordant_pairs(self) -> None:
        result = mcnemar_exact(0, 0)
        self.assertEqual(result["p_value"], 1.0)

    def test_known_exact_value(self) -> None:
        result = mcnemar_exact(0, 5)
        self.assertAlmostEqual(result["p_value"], 0.0625)

    def test_symmetric(self) -> None:
        self.assertEqual(mcnemar_exact(2, 7)["p_value"], mcnemar_exact(7, 2)["p_value"])

    def test_balanced_discordance_is_not_significant(self) -> None:
        result = mcnemar_exact(5, 5)
        self.assertGreater(result["p_value"], 0.99)

    def test_only_correct_discordance_is_counted(self) -> None:
        a = [
            {"case_id": "c1", "correct": 1},
            {"case_id": "c2", "correct": 1},
            {"case_id": "c3", "correct": 0},
        ]
        b = [
            {"case_id": "c1", "correct": 0},
            {"case_id": "c2", "correct": 1},
            {"case_id": "c3", "correct": 0},
        ]
        result = paired_discordance(a, b)
        self.assertEqual(result["discordant_a"], 1.0)
        self.assertEqual(result["discordant_b"], 0.0)
        self.assertEqual(result["paired_cases"], 3.0)

    def test_paired_difference_and_interval(self) -> None:
        a = [{"case_id": f"c{i}", "correct": 1} for i in range(9)]
        a += [{"case_id": "c9", "correct": 0}]
        b = [{"case_id": f"c{i}", "correct": 0} for i in range(9)]
        b += [{"case_id": "c9", "correct": 1}]
        result = paired_discordance(a, b)
        self.assertAlmostEqual(result["difference"], 8 / 10)
        self.assertAlmostEqual(result["p_value"], 2 * (1 + 10) / 2**10)
        self.assertLessEqual(result["ci_low"], result["difference"])
        self.assertGreaterEqual(result["ci_high"], result["difference"])
        self.assertGreater(result["min_detectable_difference"], 0.0)
        self.assertTrue(result["underpowered"])
        self.assertIn("direction", result["warning"])
        self.assertIn("pre-registered N", result["warning"])

    def test_newcombe_interval_agrees_with_the_exact_test_at_three_discordant_pairs(self) -> None:
        a = [{"case_id": f"c{i}", "correct": 1} for i in range(9)]
        a += [{"case_id": f"c{i}", "correct": 0} for i in range(9, 12)]
        b = [{"case_id": f"c{i}", "correct": 1} for i in range(12)]
        result = paired_discordance(a, b)
        self.assertAlmostEqual(result["p_value"], 0.25)
        self.assertLess(result["ci_low"], 0.0)
        self.assertGreater(result["ci_high"], 0.0)
        self.assertEqual(result["ci_method"], "Newcombe 95% interval for a paired difference")

    def test_fifty_paired_cases_are_not_flagged_underpowered(self) -> None:
        a = [{"case_id": f"c{i}", "correct": 1} for i in range(50)]
        b = [{"case_id": f"c{i}", "correct": 0} for i in range(50)]
        result = paired_discordance(a, b)
        self.assertFalse(result["underpowered"])
        self.assertEqual(result["warning"], "")
        self.assertGreater(result["p_value"], 0.0)


class ProviderErrorPairTests(unittest.TestCase):
    def test_failed_cases_are_not_counted_as_discordant_wins(self) -> None:
        a = []
        b = []
        for index in range(12):
            failed = index < 5
            a.append(
                {
                    "case_id": f"c{index}",
                    "correct": 0 if failed else 1,
                    "error": "TimeoutError" if failed else "",
                }
            )
            b.append(
                {
                    "case_id": f"c{index}",
                    "correct": 0 if failed else 1,
                    "error": "",
                }
            )
        result = paired_discordance(a, b)
        self.assertEqual(result["paired_cases"], 7.0)
        self.assertEqual(result["excluded_failed_pairs"], 5.0)
        self.assertEqual(result["discordant_a"], 0.0)
        self.assertEqual(result["discordant_b"], 0.0)
        self.assertEqual(result["p_value"], 1.0)


if __name__ == "__main__":
    unittest.main()
