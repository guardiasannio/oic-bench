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


if __name__ == "__main__":
    unittest.main()
