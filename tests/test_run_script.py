from __future__ import annotations

import unittest

import run


class RunScriptTests(unittest.TestCase):
    def test_the_team_entrypoint_is_importable(self) -> None:
        self.assertTrue(callable(run.main))

    def test_provider_aliases(self) -> None:
        self.assertEqual(run._provider("1"), "curvebend")
        self.assertEqual(run._provider("curvebe"), "curvebend")
        self.assertEqual(run._provider("curvebender"), "curvebend")
        self.assertEqual(run._provider("2"), "watsonx")
        self.assertEqual(run._provider("3"), "openai-compatible")
        self.assertEqual(run._provider("4"), "ollama")
        self.assertIsNone(run._provider("unknown"))


if __name__ == "__main__":
    unittest.main()
