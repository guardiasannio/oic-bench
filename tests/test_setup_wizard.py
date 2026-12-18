from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from oic_bench.backends import load_model_configs, save_model_configs
from oic_bench.setup_wizard import run_setup


def _watsonx(name: str, model: str) -> dict[str, Any]:
    return {
        "name": name,
        "backend": "watsonx",
        "model": model,
        "project": "project-1",
        "url": "https://us-south.ml.cloud.ibm.com",
        "key_env": "WATSONX_APIKEY",
        "label": f"watsonx:{model}",
    }


class PreserveModelsTests(unittest.TestCase):
    def test_rerun_keeps_ws4_models_and_replaces_the_primary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_model_configs(
                root,
                [
                    {
                        "name": "curvebend-old",
                        "backend": "openai_compatible",
                        "model": "old-model",
                        "base_url": "https://example.invalid/v1",
                        "key_env": "CURVEBENDER_API_KEY",
                        "label": "curvebend:old-model",
                    },
                    _watsonx("watsonx-llama", "meta-llama/llama-3-1-8b"),
                    _watsonx(
                        "watsonx-mistral",
                        "mistralai/mistral-small-3-1-24b-instruct-2503",
                    ),
                ],
            )
            result = run_setup(
                root,
                description="A car emits telemetry; decide the next action.",
                provider="curvebend",
                model="new-model",
                url="https://example.invalid/v1",
                key_env="CURVEBENDER_API_KEY",
                credential="test-key",
                skip_verify=True,
                yes=True,
                preserve_models=True,
            )
            names = [str(item["name"]) for item in load_model_configs(root)]
            self.assertEqual(result["config"]["name"], "curvebend-new-model")
            self.assertEqual(names[0], "curvebend-new-model")
            self.assertIn("watsonx-llama", names)
            self.assertIn("watsonx-mistral", names)
            self.assertNotIn("curvebend-old", names)

    def test_fresh_setup_still_writes_only_the_chosen_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_model_configs(
                root, [_watsonx("watsonx-llama", "meta-llama/llama-3-1-8b")]
            )
            run_setup(
                root,
                description="A car emits telemetry; decide the next action.",
                provider="curvebend",
                model="new-model",
                url="https://example.invalid/v1",
                key_env="CURVEBENDER_API_KEY",
                credential="test-key",
                skip_verify=True,
                yes=True,
            )
            names = [str(item["name"]) for item in load_model_configs(root)]
            self.assertEqual(names, ["curvebend-new-model"])


if __name__ == "__main__":
    unittest.main()
