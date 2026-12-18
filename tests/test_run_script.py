from __future__ import annotations

import unittest

import run


class RunScriptTests(unittest.TestCase):
    def test_the_team_entrypoint_is_importable(self) -> None:
        self.assertTrue(callable(run.main))

    def test_watsonx_test_entries(self) -> None:
        entries = run._watsonx_entries(
            ["meta-llama/llama-3-3-70b-instruct", "mistralai/mistral-small-3-1-24b-instruct"],
            "https://us-south.ml.cloud.ibm.com",
            "WATSONX_APIKEY",
            "project-1",
        )
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["backend"], "watsonx")
        self.assertEqual(entries[0]["project"], "project-1")
        self.assertEqual(entries[0]["key_env"], "WATSONX_APIKEY")

    def test_watsonx_multi_select(self) -> None:
        available = [
            "meta-llama/llama-3-3-70b-instruct",
            "mistralai/mistral-small-3-1-24b-instruct-2503",
            "meta-llama/llama-3-1-8b",
        ]
        self.assertEqual(
            run._resolve_watsonx_models("1,3", available),
            ["meta-llama/llama-3-3-70b-instruct", "meta-llama/llama-3-1-8b"],
        )
        mixed = run._resolve_watsonx_models(
            "2, meta-llama/llama-3-3-70b-instruct,2", available
        )
        self.assertEqual(
            mixed,
            [
                "mistralai/mistral-small-3-1-24b-instruct-2503",
                "meta-llama/llama-3-3-70b-instruct",
            ],
        )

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
