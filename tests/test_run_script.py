from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_watsonx_decision_filter_removes_embedding_models(self) -> None:
        self.assertTrue(run._is_watsonx_decision_model("ibm/granite-4-h-small"))
        self.assertTrue(
            run._is_watsonx_decision_model("meta-llama/llama-3-3-70b-instruct")
        )
        self.assertFalse(
            run._is_watsonx_decision_model("sentence-transformers/all-minilm-l6-v2")
        )
        self.assertFalse(run._is_watsonx_decision_model("ibm/granite-embedding-278m"))

    def test_watsonx_primary_and_sweep_split(self) -> None:
        available = ["model-a", "model-b", "model-c"]
        self.assertEqual(
            run._watsonx_primary_and_sweep("2,3", available),
            ("model-b", ["model-c"]),
        )
        self.assertEqual(
            run._watsonx_primary_and_sweep("", available),
            ("", []),
        )

    def test_watsonx_selection_accepts_numbers_and_ids(self) -> None:
        available = [
            "meta-llama/llama-3-1-8b",
            "mistralai/mistral-small-3-1-24b-instruct-2503",
        ]
        self.assertEqual(run._resolve_watsonx_models("1, 2", available), available)
        self.assertEqual(
            run._resolve_watsonx_models("mistralai/mistral-small-3-1-24b-instruct-2503", available),
            [available[1]],
        )
        self.assertEqual(run._resolve_watsonx_models("9", available), [])

    def test_provider_aliases(self) -> None:
        self.assertEqual(run._provider("1"), "curvebend")
        self.assertEqual(run._provider("curvebe"), "curvebend")
        self.assertEqual(run._provider("curvebender"), "curvebend")
        self.assertEqual(run._provider("2"), "watsonx")
        self.assertEqual(run._provider("3"), "openai-compatible")
        self.assertEqual(run._provider("4"), "ollama")
        self.assertIsNone(run._provider("unknown"))

    def test_read_use_case_returns_the_saved_paragraph(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "USE_CASE.md").write_text(
                "# Use case\n\n"
                "A car emits telemetry; decide the next action.\n\n"
                "The frozen bed for this use case lives in `data/cases/`.\n",
                encoding="utf-8",
            )
            self.assertEqual(
                run._read_use_case(root),
                "A car emits telemetry; decide the next action.",
            )
            self.assertEqual(run._read_use_case(root / "missing"), "")

    def test_workspace_env_is_loaded_without_overriding_the_shell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "CURVEBENDER_API_KEY=saved-key\nWATSONX_PROJECT_ID=saved-project\n",
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ, {"CURVEBENDER_API_KEY": "shell-key"}, clear=False
            ):
                os.environ.pop("WATSONX_PROJECT_ID", None)
                run._load_workspace_env(root)
                self.assertEqual(os.environ["CURVEBENDER_API_KEY"], "shell-key")
                self.assertEqual(os.environ["WATSONX_PROJECT_ID"], "saved-project")

    def test_provider_from_saved_config(self) -> None:
        self.assertEqual(
            run._provider_from_config(
                {"backend": "openai_compatible", "label": "curvebend:x"}
            ),
            "curvebend",
        )
        self.assertEqual(
            run._provider_from_config(
                {"backend": "openai_compatible", "label": "openai-compatible:x"}
            ),
            "openai-compatible",
        )
        self.assertEqual(
            run._provider_from_config({"backend": "watsonx"}), "watsonx"
        )
        self.assertEqual(
            run._provider_from_config({"backend": "ollama"}), "ollama"
        )
        self.assertEqual(run._provider_from_config(None), "")


class WorkspaceDefaultTests(unittest.TestCase):
    def test_a_run_builds_in_the_workspace_and_leaves_the_bundled_demo_alone(self) -> None:
        data = Path(__file__).resolve().parent.parent / "data"
        with tempfile.TemporaryDirectory() as tmp:
            clone = Path(tmp) / "clone"
            clone.mkdir()
            demo = clone / "data"
            (demo / "cases").mkdir(parents=True)
            demo_files = {
                demo / "policy.json": (data / "policy.json").read_bytes(),
                **{
                    demo / "cases" / case.name: case.read_bytes()
                    for case in (data / "cases").glob("*.json")
                },
            }
            for path, content in demo_files.items():
                path.write_bytes(content)

            calls: dict[str, object] = {}

            def fake_generate_bed(root, description, model_name=None, replace=False):
                target = Path(root) / "data"
                (target / "cases").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(data / "policy.json", target / "policy.json")
                for case in (data / "cases").glob("*.json"):
                    shutil.copyfile(case, target / "cases" / case.name)
                calls["bed_root"] = Path(root)
                return {"ok": True}

            def fake_run_all(root, **kwargs):
                calls["run_root"] = Path(root)
                return {
                    "summary": {"runs": []},
                    "best_context": "D_graph",
                    "report": str(Path(root) / "reports" / "report.html"),
                    "story": str(Path(root) / "reports" / "story.md"),
                }

            current = Path.cwd()
            os.chdir(clone)
            try:
                with mock.patch.object(run, "generate_bed", fake_generate_bed), mock.patch.object(
                    run, "run_all", fake_run_all
                ):
                    code = run.main(
                        [
                            "--yes",
                            "--description",
                            "Decide whether a pump needs service.",
                            "--provider",
                            "4",
                            "--model",
                            "fake-model",
                            "--skip-verify",
                        ]
                    )
            finally:
                os.chdir(current)

            self.assertEqual(code, 0)
            workspace = (clone / "workspace").resolve()
            self.assertEqual(calls.get("bed_root"), workspace)
            self.assertEqual(calls.get("run_root"), workspace)
            self.assertTrue((workspace / "data" / "policy.json").is_file())
            for path, content in demo_files.items():
                self.assertEqual(
                    path.read_bytes(), content, f"the demo file {path} was overwritten"
                )


if __name__ == "__main__":
    unittest.main()
