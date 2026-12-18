from __future__ import annotations

import json
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import run
from oic_bench.setup_wizard import run_setup

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"

CURVEBEND_PRIMARY = {
    "name": "curvebend-old-primary",
    "backend": "openai_compatible",
    "model": "old-primary-model",
    "base_url": "https://example.invalid/v1",
    "key_env": "CURVEBENDER_API_KEY",
    "label": "curvebend:old-primary-model",
}
WATSONX_SWEEP = [
    {
        "name": f"watsonx-{model}",
        "backend": "watsonx",
        "model": model,
        "project": "project-1",
        "url": "https://us-south.ml.cloud.ibm.com",
        "key_env": "WATSONX_APIKEY",
        "label": f"watsonx:{model}",
    }
    for model in ("model-one", "model-two")
]


def _write_models(workspace: Path, models: list[dict]) -> None:
    (workspace / "models.json").write_text(
        json.dumps({"models": models}, indent=2) + "\n", encoding="utf-8"
    )


def _saved_models(workspace: Path) -> list[dict]:
    return json.loads((workspace / "models.json").read_text(encoding="utf-8"))["models"]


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


class RerunTests(unittest.TestCase):
    """Issue #24: a rerun must reuse the saved setup and keep the WS4 sweep."""

    def test_rerun_keeps_the_ws4_sweep_and_replaces_only_the_primary(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            _write_models(workspace, [CURVEBEND_PRIMARY, *WATSONX_SWEEP])
            run_setup(
                workspace,
                description="Decide whether a pump needs service.",
                provider="curvebend",
                model="new-primary-model",
                credential="fake-key-not-a-real-credential",
                skip_verify=True,
                yes=True,
            )
            saved = _saved_models(workspace)
            names = [str(item["name"]) for item in saved]
            self.assertEqual(names[0], "curvebend-new-primary-model")
            self.assertNotIn("curvebend-old-primary", names)
            for entry in WATSONX_SWEEP:
                self.assertIn(entry["name"], names)
            self.assertEqual(len(names), 3)
            self.assertEqual(
                [item for item in saved if item["name"] == "curvebend-new-primary-model"][0]["model"],
                "new-primary-model",
            )

    def test_rerun_reads_the_saved_use_case_and_credential(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            description = "Decide whether a pump needs service."
            run_setup(
                workspace,
                description=description,
                provider="curvebend",
                model="primary-model",
                credential="fake-key-not-a-real-credential",
                skip_verify=True,
                yes=True,
            )
            # A rerun is a new process: only .env survives, not os.environ.
            previous = os.environ.pop("CURVEBENDER_API_KEY", None)
            try:
                self.assertEqual(run.saved_description(workspace), description)
                self.assertEqual(
                    run.saved_credential(workspace, "CURVEBENDER_API_KEY"),
                    "fake-key-not-a-real-credential",
                )
            finally:
                if previous is not None:
                    os.environ["CURVEBENDER_API_KEY"] = previous
            self.assertEqual(
                (workspace / ".env").stat().st_mode & 0o777,
                0o600,
                "the saved credential must stay private",
            )

    def test_openai_compatible_defaults_to_openai_api_key(self) -> None:
        self.assertEqual(run.default_key_env("openai-compatible"), "OPENAI_API_KEY")
        self.assertEqual(run.default_key_env("curvebend"), "CURVEBENDER_API_KEY")
        self.assertEqual(run.default_key_env("watsonx"), "WATSONX_APIKEY")
        self.assertEqual(run.resolve_key_env("openai-compatible", None), "OPENAI_API_KEY")
        self.assertEqual(run.resolve_key_env("openai-compatible", "MY_KEY"), "MY_KEY")

    def test_a_saved_curvebend_setup_does_not_leak_into_provider_three(self) -> None:
        with TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            saved = dict(CURVEBEND_PRIMARY, key_env="CUSTOM_CURVEBEND_KEY")
            _write_models(workspace, [saved])
            self.assertEqual(
                run.resolve_key_env("openai-compatible", None, workspace),
                "OPENAI_API_KEY",
            )
            self.assertEqual(
                run.resolve_key_env("curvebend", None, workspace),
                "CUSTOM_CURVEBEND_KEY",
            )


class WorkspaceDefaultTests(unittest.TestCase):
    """Issue #24: a run builds in its own workspace, not in the bundled demo."""

    def test_workspace_defaults_to_a_separate_gitignored_directory(self) -> None:
        self.assertEqual(run.build_parser().parse_args([]).workspace, "workspace")
        ignored = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("/workspace/", ignored)

    def test_a_run_builds_in_the_workspace_and_leaves_the_bundled_demo_alone(self) -> None:
        with TemporaryDirectory() as tmp:
            clone = Path(tmp)
            demo = clone / "data"
            (demo / "cases").mkdir(parents=True)
            demo_files = {
                demo / "policy.json": (DATA / "policy.json").read_bytes(),
                **{
                    demo / "cases" / case.name: case.read_bytes()
                    for case in (DATA / "cases").glob("*.json")
                },
            }
            for path, content in demo_files.items():
                path.write_bytes(content)

            calls: dict[str, object] = {}

            def fake_generate_bed(root, description, model_name=None, replace=False):
                target = Path(root) / "data"
                (target / "cases").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DATA / "policy.json", target / "policy.json")
                for case in (DATA / "cases").glob("*.json"):
                    shutil.copyfile(case, target / "cases" / case.name)
                calls["bed_root"] = Path(root)
                calls["description"] = description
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
                self.assertEqual(path.read_bytes(), content, f"the demo file {path} was overwritten")


if __name__ == "__main__":
    unittest.main()
