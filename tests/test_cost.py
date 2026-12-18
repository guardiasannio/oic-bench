from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from oic_bench.backends import (
    DEFAULT_PRICES,
    BudgetExceeded,
    CostTracker,
    StubBackend,
    default_model_configs,
    make_backend,
    save_model_configs,
)


class CostTrackerTests(unittest.TestCase):
    def test_spend_below_cap(self) -> None:
        tracker = CostTracker(cap_usd=1.0)
        tracker.add(0.4)
        tracker.add(0.5)
        self.assertAlmostEqual(tracker.spent_usd, 0.9)
        self.assertAlmostEqual(tracker.remaining(), 0.1)

    def test_cap_is_hard(self) -> None:
        tracker = CostTracker(cap_usd=1.0)
        tracker.add(1.0)
        with self.assertRaises(BudgetExceeded):
            tracker.add(0.01)

    def test_negative_cost_is_ignored(self) -> None:
        tracker = CostTracker(cap_usd=1.0)
        tracker.add(-5.0)
        self.assertEqual(tracker.spent_usd, 0.0)

    def test_conservative_prices_are_positive(self) -> None:
        self.assertGreater(DEFAULT_PRICES["input_per_million"], 0)
        self.assertGreater(DEFAULT_PRICES["output_per_million"], 0)


class StubBackendTests(unittest.TestCase):
    def test_stub_is_free(self) -> None:
        backend = StubBackend()
        result = backend.complete("hello")
        self.assertEqual(result.cost_usd, 0.0)
        self.assertGreater(result.input_tokens, 0)

    def test_stub_does_not_use_network(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            save_model_configs(workspace, default_model_configs())
            tracker = CostTracker(cap_usd=2.0)
            backend = make_backend(default_model_configs()[0], workspace, tracker)
            result = backend.complete("no network here")
            self.assertEqual(result.cost_usd, 0.0)
            self.assertEqual(tracker.spent_usd, 0.0)


if __name__ == "__main__":
    unittest.main()
