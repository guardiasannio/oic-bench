"""Provider timeouts and HTTP errors must not be scored as wrong answers.

The fake backends below raise only ``TimeoutError`` or a provider error, so the
tests exercise the retry and scoring contract without a network call.
"""

from __future__ import annotations

import csv
import unittest
import urllib.error
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from oic_bench.backends import (
    BackendResult,
    StubBackend,
    WatsonxApiError,
    is_timeout_error,
)
from oic_bench.bed import load_cases
from oic_bench.runner import execute_run
from oic_bench.scoring import _run_entry
from oic_bench.workspace import init_workspace


def _http_error(status: int) -> urllib.error.HTTPError:
    # fp=None keeps the fake error off urllib's temp-file cleanup path.
    return urllib.error.HTTPError("https://example.invalid", status, "error", {}, None)


class _TimeoutThenOkBackend(StubBackend):
    """Fails at the configured 120 s timeout, succeeds once the retry raises it."""

    def __init__(self, recover_at: float = 600.0) -> None:
        super().__init__()
        self.timeout = 120.0
        self.recover_at = recover_at
        self.timeouts: list[float] = []

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        self.timeouts.append(self.timeout)
        if self.timeout < self.recover_at:
            raise TimeoutError("The read operation timed out")
        return super().complete(prompt, temperature)


class _AlwaysFailingBackend(StubBackend):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.timeout = 120.0
        self.error = error
        self.calls = 0

    def complete(self, prompt: str, temperature: float = 0.0) -> BackendResult:
        self.calls += 1
        raise self.error


class TimeoutDetectionTests(unittest.TestCase):
    def test_socket_timeouts_are_retryable(self) -> None:
        self.assertTrue(is_timeout_error(TimeoutError("timed out")))
        self.assertTrue(
            is_timeout_error(urllib.error.URLError(TimeoutError("timed out")))
        )

    def test_http_errors_are_not_retryable(self) -> None:
        for status in (401, 403, 404, 429, 500, 503):
            with self.subTest(status=status):
                error = _http_error(status)
                try:
                    self.assertFalse(is_timeout_error(error))
                finally:
                    error.close()
        self.assertFalse(is_timeout_error(WatsonxApiError("HTTP 500", status=500)))
        self.assertFalse(is_timeout_error(RuntimeError("missing environment variable")))


class RetryTests(unittest.TestCase):
    def _workspace(self, temp: str) -> Path:
        workspace = Path(temp)
        init_workspace(workspace)
        return workspace

    def test_a_timeout_is_retried_once_at_the_longer_timeout(self) -> None:
        with TemporaryDirectory() as temp:
            workspace = self._workspace(temp)
            cases = load_cases(workspace / "data")
            backend = _TimeoutThenOkBackend()
            config = {
                "name": "fake",
                "backend": "openai_compatible",
                "model": "fake",
                "timeout": 120.0,
            }
            with mock.patch("oic_bench.runner.make_backend", return_value=backend):
                manifest = execute_run(
                    workspace,
                    "ws2",
                    config,
                    "D_graph",
                    "single_call",
                    timeout=120.0,
                )

            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["failed_cases"], 0)
            self.assertEqual(manifest["retries"], len(cases))
            self.assertEqual(manifest["timeout_s"], 120.0)
            self.assertEqual(manifest["retry_timeout_s"], 600.0)
            self.assertEqual(backend.timeouts[0], 120.0)
            self.assertIn(600.0, backend.timeouts)
            self.assertTrue(any("retried" in note for note in manifest["notes"]))

            csv_path = workspace / "results" / manifest["run_id"] / "cases.csv"
            with open(csv_path, newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["attempt"] for row in rows}, {"2"})
            self.assertEqual({row["retry_of"] for row in rows}, {"1"})
            self.assertTrue(all("TimeoutError" in row["retry_note"] for row in rows))

    def test_the_run_time_timeout_overrides_the_model_config(self) -> None:
        with TemporaryDirectory() as temp:
            workspace = self._workspace(temp)
            backend = _TimeoutThenOkBackend(recover_at=240.0)
            config = {
                "name": "fake",
                "backend": "openai_compatible",
                "model": "fake",
                "timeout": 30.0,
            }
            with mock.patch("oic_bench.runner.make_backend", return_value=backend):
                execute_run(
                    workspace,
                    "ws2",
                    config,
                    "D_graph",
                    "single_call",
                    timeout=240.0,
                )
            self.assertEqual(backend.timeouts[0], 240.0)

    def test_provider_errors_are_not_retried(self) -> None:
        for error in (
            WatsonxApiError("HTTP 500", status=500),
            _http_error(401),
            RuntimeError("missing environment variable: CURVEBENDER_API_KEY"),
        ):
            with self.subTest(error=type(error).__name__):
                try:
                    with TemporaryDirectory() as temp:
                        workspace = self._workspace(temp)
                        cases = load_cases(workspace / "data")
                        backend = _AlwaysFailingBackend(error)
                        config = {
                            "name": "fake",
                            "backend": "openai_compatible",
                            "model": "fake",
                            "timeout": 120.0,
                        }
                        with mock.patch(
                            "oic_bench.runner.make_backend", return_value=backend
                        ):
                            manifest = execute_run(
                                workspace, "ws2", config, "D_graph", "single_call"
                            )
                        self.assertEqual(manifest["status"], "failed")
                        self.assertEqual(manifest["failed_cases"], len(cases))
                        self.assertEqual(manifest["retries"], 0)
                        self.assertEqual(backend.calls, len(cases))
                finally:
                    if isinstance(error, urllib.error.HTTPError):
                        error.close()


class ScoringTests(unittest.TestCase):
    def _manifest(self, status: str = "failed") -> dict:
        return {
            "run_id": "r",
            "phase": "full",
            "model": "m",
            "model_id": "m",
            "backend": "openai_compatible",
            "group": "curvebend",
            "status": status,
            "actions": ["intervene", "do_nothing", "escalate"],
            "escalation_action": "escalate",
            "cost_usd": 0.5,
        }

    def _row(self, case: int, *, error: str = "") -> dict:
        if error:
            return {
                "case_id": f"case-{case:03d}",
                "decision": "error",
                "rule": "R-ERROR",
                "gold_decision": "intervene",
                "gold_rule": "R-IRRIGATE-DRY",
                "correct": "0",
                "decision_rule": "0",
                "safe": "0",
                "tokens_in": "0",
                "tokens_out": "0",
                "latency_ms": "0",
                "model_calls": "0",
                "error": error,
            }
        return {
            "case_id": f"case-{case:03d}",
            "decision": "intervene",
            "rule": "R-IRRIGATE-DRY",
            "gold_decision": "intervene",
            "gold_rule": "R-IRRIGATE-DRY",
            "correct": "1",
            "decision_rule": "1",
            "safe": "1",
            "tokens_in": "100",
            "tokens_out": "20",
            "latency_ms": "100",
            "model_calls": "1",
            "error": "",
        }

    def test_a_provider_error_is_not_a_wrong_answer(self) -> None:
        rows = [self._row(index) for index in range(11)]
        rows.append(self._row(99, error="TimeoutError: The read operation timed out"))
        entry = _run_entry(self._manifest(), rows, 12)

        self.assertEqual(entry["correct_rate"], 1.0)
        self.assertEqual(entry["decision_rule_rate"], 1.0)
        self.assertEqual(entry["safe_rate"], 1.0)
        self.assertEqual(entry["correct_count"], 11)
        self.assertEqual(entry["failed_cases"], 1)
        self.assertAlmostEqual(entry["error_rate"], 1 / 12)
        self.assertAlmostEqual(entry["coverage"], 11 / 12)
        self.assertEqual(entry["cell_state"], "partial")

    def test_a_cell_with_no_measured_case_is_failed_not_perfect(self) -> None:
        rows = [self._row(index, error="WatsonxApiError: HTTP 500") for index in range(12)]
        entry = _run_entry(self._manifest(), rows, 12)
        self.assertIsNone(entry["correct_rate"])
        self.assertEqual(entry["failed_cases"], 12)
        self.assertEqual(entry["error_rate"], 1.0)
        self.assertEqual(entry["coverage"], 0.0)
        self.assertEqual(entry["cell_state"], "failed")


if __name__ == "__main__":
    unittest.main()
