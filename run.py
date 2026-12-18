#!/usr/bin/env python3
"""OIC team entrypoint: three answers, then WS1-WS4 and the report.

    python3 run.py

It asks for (1) the use case, (2) the provider and API key, (3) the model.
Then it builds the frozen bed, runs WS1-WS4, writes reports/report.html and
prints three results: best context, cost, report path.

The run writes to ./workspace by default, so the bundled demo in data/ stays
the demo. A rerun reuses the saved use case, the key in .env and the saved
models; it replaces only the primary model and keeps the WS4 sweep.

Nothing else needs to be installed. Python 3.10+ and one model endpoint
are enough.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if sys.version_info < (3, 10):
    # The colleague runs `python3 run.py`; find a newer interpreter and use it.
    for candidate in ("python3.14", "python3.13", "python3.12", "python3.11", "python3.10"):
        executable = shutil.which(candidate)
        if executable:
            os.execv(executable, [executable, *sys.argv])
    print(
        "oic-bench needs Python 3.10 or newer. Install it, then run `python3 run.py` again.",
        file=sys.stderr,
    )
    raise SystemExit(2)

from oic_bench.backends import (
    CostTracker,
    WatsonxBackend,
    load_model_configs,
    models_path,
    save_model_configs,
)
from oic_bench.bed import answer_key, load_cases, load_policy
from oic_bench.generate_bed import generate_bed
from oic_bench.runner import run_all
from oic_bench.setup_wizard import (
    CURVEBEND_DEFAULT_MODEL,
    CURVEBEND_URL,
    load_use_case,
    run_setup,
    save_credential,
)
from oic_bench.util import env_value
from oic_bench.workspace import init_workspace

PROVIDERS = {
    "1": "curvebend",
    "2": "watsonx",
    "3": "openai-compatible",
    "4": "ollama",
    "curvebend": "curvebend",
    "curvebender": "curvebend",
    "curvebe": "curvebend",
    "cb": "curvebend",
    "openai-compatible": "openai-compatible",
    "openai": "openai-compatible",
    "watsonx": "watsonx",
    "ollama": "ollama",
}

DEFAULT_MODELS = {
    "curvebend": CURVEBEND_DEFAULT_MODEL,
    "openai-compatible": "",
    "watsonx": "meta-llama/llama-3-3-70b-instruct",
    "ollama": "granite4.1:8b",
}

NO_KEY_GUIDE = """\
No model key yet?
  1. IBM CurveBend: ask the OIC team for a key; set CURVEBENDER_API_KEY, or paste it when asked.
  2. IBM watsonx.ai: you need an IBM Cloud API key and a watsonx.ai project id.
     - API key: IBM Cloud -> Manage -> Access (IAM) -> API keys.
     - Project: watsonx.ai -> Projects -> open or create a project; copy its project id.
  3. OpenAI-compatible: any endpoint that speaks /chat/completions; give its base URL and key.
  4. Local Ollama: install from https://ollama.com, then `ollama pull granite4.1:8b`.
  5. No model at all: see the flow on the bundled demo with the deterministic stub:
     python3 -m oic_bench.cli init && python3 -m oic_bench.cli all --yes
"""

WATSONX_GUIDE = """\
watsonx.ai needs two things:
  - an IBM Cloud API key: IBM Cloud -> Manage -> Access (IAM) -> API keys.
  - a watsonx.ai project id: watsonx.ai -> Projects -> your project -> Manage -> copy the project id.
If you have neither, answer N; the run continues on the primary model.
"""

# A run writes here, not into the repository root: the bundled demo in data/
# stays the demo. The directory is gitignored.
DEFAULT_WORKSPACE = "workspace"

DEFAULT_KEY_ENV = {
    "curvebend": "CURVEBENDER_API_KEY",
    "openai-compatible": "OPENAI_API_KEY",
    "watsonx": "WATSONX_APIKEY",
}

BACKEND_FOR_PROVIDER = {
    "curvebend": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "watsonx": "watsonx",
    "ollama": "ollama",
}


def default_key_env(provider: str) -> str:
    """The key variable a provider uses when nothing is saved yet."""
    return DEFAULT_KEY_ENV.get(provider, "")


def saved_primary(root: Path) -> dict[str, Any]:
    """The primary model saved by an earlier run: the first entry of models.json."""
    if not models_path(root).is_file():
        return {}
    models = load_model_configs(root)
    return dict(models[0]) if models else {}


def saved_setup(root: Path, provider: str) -> dict[str, Any]:
    """The saved primary, only when it belongs to the provider chosen now."""
    primary = saved_primary(root)
    if str(primary.get("backend", "")) != BACKEND_FOR_PROVIDER.get(provider):
        return {}
    label = str(primary.get("label", ""))
    if label and not label.startswith(f"{provider}:"):
        # curvebend and openai-compatible share a backend; their labels do not.
        return {}
    return primary


def resolve_key_env(provider: str, explicit: str | None, root: Path | None = None) -> str:
    """The key variable: explicit flag, else the saved one, else the provider default."""
    if explicit:
        return explicit
    if root is not None:
        saved = saved_setup(root, provider)
        if saved.get("key_env"):
            return str(saved["key_env"])
    return default_key_env(provider)


def saved_credential(root: Path, key_env: str) -> str:
    """A key from the environment or the gitignored .env. It is never printed."""
    if not key_env:
        return ""
    return env_value(key_env, root) or ""


def saved_description(root: Path) -> str:
    """The use case saved by an earlier run, so a rerun does not ask again."""
    return load_use_case(root)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Ask three things, then build and run the OIC context study.",
    )
    parser.add_argument(
        "--workspace",
        default=DEFAULT_WORKSPACE,
        help=f"where to put data/ and results/ (default: ./{DEFAULT_WORKSPACE})",
    )
    parser.add_argument("--description", help="use case in one paragraph")
    parser.add_argument("--provider", help="curvebender | watsonx | ollama")
    parser.add_argument("--model", help="model id")
    parser.add_argument("--url", help="base URL for an OpenAI-compatible endpoint")
    parser.add_argument("--key-env", help="environment variable that holds the key")
    parser.add_argument("--project", help="watsonx project id")
    parser.add_argument("--yes", action="store_true", help="no prompts; all values must be flags")
    parser.add_argument("--skip-verify", action="store_true", help="save the model without a probe")
    parser.add_argument("--cap-usd", type=float, default=2.0, help="hard cost cap per process")
    parser.add_argument(
        "--watsonx-test-model",
        action="append",
        dest="watsonx_test_model",
        help="add a watsonx model to the WS4 sweep (repeatable)",
    )
    parser.add_argument("--watsonx-project")
    parser.add_argument("--watsonx-key-env")
    parser.add_argument("--watsonx-url")
    return parser


def _discover_models(url: str, key_env: str, workspace: Path | None = None) -> list[str]:
    """List the provider's chat models from the saved key alone."""
    key = saved_credential(workspace, key_env) if workspace is not None else env_value(key_env)
    if not key:
        return []
    request = urllib.request.Request(
        f"{url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return []
    ids = [str(item.get("id")) for item in data.get("data", []) if item.get("id")]
    return [
        model_id
        for model_id in ids
        if not any(word in model_id.lower() for word in ("embed", "rerank", "whisper", "tts"))
    ]


def _resolve_watsonx_models(selection: str, available: list[str]) -> list[str]:
    """Resolve a mixed list of numbers and ids against the member's own model list."""
    chosen: list[str] = []
    for part in selection.split(","):
        part = part.strip()
        if not part:
            continue
        if part.isdigit():
            index = int(part) - 1
            if 0 <= index < len(available):
                model = available[index]
                if model not in chosen:
                    chosen.append(model)
        elif part not in chosen:
            chosen.append(part)
    return chosen


def _list_watsonx_models(
    url: str, key_env: str, project: str, workspace: Path | None = None
) -> list[str]:
    """List the text models of the member's project, from the member's key.

    Nothing is assumed about the project: the list comes from
    /ml/v1/foundation_model_specs. Base, embedding, rerank and TTM models are
    filtered out because they are not decision models for this harness.
    """
    try:
        token = WatsonxBackend(
            model="",
            tracker=CostTracker(cap_usd=0.0),
            project=project,
            url=url,
            key_env=key_env,
            workspace=workspace,
        )._token()
        request = urllib.request.Request(
            f"{url.rstrip('/')}/ml/v1/foundation_model_specs?version=2024-05-01",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            method="GET",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError):
        return []
    ids = sorted(
        {
            str(item.get("model_id"))
            for item in data.get("resources", [])
            if item.get("model_id")
        }
    )
    return [
        model_id
        for model_id in ids
        if not any(word in model_id.lower() for word in ("embedding", "rerank", "rtrvr", "slate", "e5", "ttm", "-base", "gptq"))
    ]


def _watsonx_entries(
    models: list[str], url: str, key_env: str, project: str
) -> list[dict[str, str]]:
    return [
        {
            "name": f"watsonx-{model}",
            "backend": "watsonx",
            "model": model,
            "project": project,
            "url": url,
            "key_env": key_env,
            "label": f"watsonx:{model}",
        }
        for model in models
        if model
    ]


def _pick_default(ids: list[str]) -> str:
    for needle in ("deepseek-v4.1", "deepseek-v4", "granite-5", "granite"):
        for model_id in ids:
            if needle in model_id.lower():
                return model_id
    return ids[0] if ids else ""


def _ask(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{label}{suffix}: ").strip()
    return value or default


def _provider(value: str) -> str | None:
    return PROVIDERS.get(value.strip().lower())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    root = Path(args.workspace).expanduser().resolve()
    interactive = sys.stdin.isatty() and not args.yes

    # 1/3 — the use case. A rerun reuses the one saved with the workspace.
    saved_text = saved_description(root)
    description = args.description or saved_text
    if not args.description and saved_text:
        print(
            f"Using the saved use case from {root / 'USE_CASE.md'} "
            "(pass --description to replace it)."
        )
    if not description:
        if not interactive:
            print(
                "missing --description (and no saved USE_CASE.md in the workspace)",
                file=sys.stderr,
            )
            return 2
        description = _ask("1/3  Use case in one paragraph (decision, domain, evidence)")
        if not description.strip():
            print("the use case cannot be empty", file=sys.stderr)
            return 2

    init_workspace(root, demo=False)

    # 2/3 — provider and credential
    provider_raw = args.provider
    if not provider_raw:
        if not interactive:
            print("missing --provider", file=sys.stderr)
            return 2
        while True:
            print("2/3  Provider")
            print("     1. IBM CurveBend (key only)")
            print("     2. IBM watsonx.ai")
            print("     3. Another OpenAI-compatible endpoint")
            print("     4. Local Ollama")
            print("     5. I do not have a key yet; show the options")
            provider_raw = _ask("     choice", "1")
            if provider_raw.strip() == "5":
                print(NO_KEY_GUIDE)
                continue
            break
    provider = _provider(provider_raw)
    if provider is None:
        print(f"unknown provider: {provider_raw}", file=sys.stderr)
        if provider_raw.strip() == "5":
            print(NO_KEY_GUIDE)
        return 2

    # A rerun reuses the saved endpoint, key variable, project and model.
    saved = saved_setup(root, provider)
    url = args.url
    key_env = args.key_env
    project = args.project
    credential: str | None = None
    preferred_model = ""

    if provider == "curvebend":
        # The colleague has a key, not our wrapper script: the endpoint and the
        # default model are built in, and the model list comes from the key.
        url = url or str(saved.get("base_url") or "") or CURVEBEND_URL
        key_env = resolve_key_env(provider, key_env, root)
        if not saved_credential(root, key_env):
            if not interactive:
                print(f"missing credential: set {key_env}", file=sys.stderr)
                print(NO_KEY_GUIDE, file=sys.stderr)
                return 2
            print(NO_KEY_GUIDE)
            credential = getpass.getpass(f"     {key_env}: ").strip()
            if credential:
                os.environ[key_env] = credential
            else:
                print("Stopped. Rerun and choose watsonx (2) or Ollama (4).")
                return 2
        ids = _discover_models(url, key_env, root)
        preferred_model = _pick_default(ids)
        if ids:
            print(f"     models available: {', '.join(ids[:8])}")
    elif provider == "openai-compatible":
        url = url or str(saved.get("base_url") or "")
        if not url:
            if not interactive:
                print("missing --url", file=sys.stderr)
                return 2
            url = _ask("     Base URL (ends before /chat/completions)")
        key_env = resolve_key_env(provider, key_env, root)
        if not saved_credential(root, key_env):
            if not interactive:
                print(f"missing credential: set {key_env}", file=sys.stderr)
                return 2
            credential = getpass.getpass(f"     {key_env}: ").strip()
    elif provider == "watsonx":
        project = (
            project
            or str(saved.get("project") or "")
            or env_value("WATSONX_PROJECT_ID", root)
            or ""
        )
        if not project:
            if not interactive:
                print("missing --project (or WATSONX_PROJECT_ID)", file=sys.stderr)
                return 2
            project = _ask("     Project id")
        key_env = resolve_key_env(provider, key_env, root)
        if not saved_credential(root, key_env):
            if not interactive:
                print(f"missing credential: set {key_env}", file=sys.stderr)
                return 2
            credential = getpass.getpass(f"     {key_env}: ").strip()
        url = url or str(saved.get("url") or "") or "https://us-south.ml.cloud.ibm.com"
    else:
        url = url or str(saved.get("base_url") or "") or "http://localhost:11434"

    # 3/3 — the model. The saved primary is the default, so Enter keeps it.
    model = args.model
    if not model:
        default = preferred_model or str(saved.get("model") or "") or DEFAULT_MODELS[provider]
        if not interactive:
            if not default:
                print("missing --model", file=sys.stderr)
                return 2
            model = default
        else:
            model = _ask("3/3  Model id", default)
    if not model:
        print("the model id cannot be empty", file=sys.stderr)
        return 2

    try:
        setup = run_setup(
            root,
            description=description,
            provider=provider,
            model=model,
            url=url,
            key_env=key_env,
            project=project,
            credential=credential,
            skip_verify=args.skip_verify,
            yes=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    primary_name = str((setup.get("config") or {}).get("name", ""))
    test_models = [str(item) for item in (args.watsonx_test_model or [])]
    watsonx_url = (
        args.watsonx_url
        or env_value("WATSONX_URL", root)
        or "https://us-south.ml.cloud.ibm.com"
    )
    watsonx_key_env = args.watsonx_key_env or "WATSONX_APIKEY"
    watsonx_project = args.watsonx_project or env_value("WATSONX_PROJECT_ID", root)
    if interactive and provider != "watsonx":
        answer = input(
            "\n4/4  Add IBM watsonx.ai models to the WS4 sweep? [y/N] "
        ).strip().lower()
        if answer in {"y", "yes"}:
            if not watsonx_project or not saved_credential(root, watsonx_key_env):
                print(WATSONX_GUIDE)
            if not watsonx_project:
                watsonx_project = input("     watsonx project id: ").strip()
            if not saved_credential(root, watsonx_key_env):
                watsonx_credential = getpass.getpass(f"     {watsonx_key_env}: ").strip()
                if watsonx_credential:
                    save_credential(root, watsonx_key_env, watsonx_credential)
            if watsonx_project and saved_credential(root, watsonx_key_env):
                available = _list_watsonx_models(
                    watsonx_url, watsonx_key_env, watsonx_project, root
                )
                if available:
                    print("     watsonx text models in your project:")
                    for index, model_id in enumerate(available, 1):
                        print(f"       {index}. {model_id}")
                    chosen = input(
                        "     Select one or more by number or id, comma-separated: "
                    ).strip()
                    test_models = _resolve_watsonx_models(chosen, available)
                else:
                    print(
                        "     could not list the models of this project; type the ids.",
                        file=sys.stderr,
                    )
                    chosen = input("     watsonx model ids, comma-separated: ").strip()
                    test_models = [item.strip() for item in chosen.split(",") if item.strip()]
            else:
                print("watsonx models skipped: key or project missing", file=sys.stderr)
    if test_models:
        if not watsonx_project:
            print("watsonx models skipped: project id missing", file=sys.stderr)
            test_models = []
        if test_models and not saved_credential(root, watsonx_key_env):
            if interactive:
                watsonx_credential = getpass.getpass(f"     {watsonx_key_env}: ").strip()
                if watsonx_credential:
                    save_credential(root, watsonx_key_env, watsonx_credential)
            else:
                print(f"watsonx models skipped: {watsonx_key_env} is empty", file=sys.stderr)
                test_models = []
        if test_models:
            try:
                WatsonxBackend(
                    model=test_models[0],
                    tracker=CostTracker(cap_usd=0.0),
                    project=watsonx_project,
                    url=watsonx_url,
                    key_env=watsonx_key_env,
                    workspace=root,
                )._token()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"watsonx models skipped: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                test_models = []
        if test_models:
            configs = load_model_configs(root)
            names = {str(item.get("name")) for item in configs}
            for entry in _watsonx_entries(
                test_models, watsonx_url, watsonx_key_env, watsonx_project
            ):
                if entry["name"] not in names:
                    configs.append(entry)
            save_model_configs(root, configs)
            print(f"     watsonx models added for WS4: {', '.join(test_models)}")

    bed_dir = root / "data"
    cases = list((bed_dir / "cases").glob("*.json"))
    if not (bed_dir / "policy.json").is_file() or not cases:
        print(f"Building the bed in {bed_dir} from the description ...")
        generated = generate_bed(
            root,
            description,
            model_name=setup["config"]["name"],
            replace=True,
        )
        if not generated.get("ok"):
            print("The model could not produce a valid bed:", file=sys.stderr)
            for problem in generated.get("errors", []):
                print(f"  - {problem}", file=sys.stderr)
            print(
                f"Use a stronger model, or put cases and policy.json in {bed_dir} and rerun.",
                file=sys.stderr,
            )
            return 1
    else:
        print(f"Using the saved bed in {bed_dir}.")

    cases = load_cases(root / "data")
    policy = load_policy(root / "data")
    key = answer_key(cases, policy)
    if interactive:
        print("\nBed — review the data and the rules before the test:")
        print("  actions:", ", ".join(str(action) for action in policy.get("actions", [])))
        print("  rules:")
        for rule in sorted(policy.get("rules", []), key=lambda item: -float(item.get("priority", 0))):
            print(f"    {rule.get('id')} -> {rule.get('decision')}  {rule.get('when')}")
        print("  cases:")
        for case in cases:
            entry = key["cases"][case["id"]]
            traps = ",".join(case.get("adversarial", []) or []) or "none"
            print(
                f"    {case['id']:32} {traps:22} "
                f"{entry['decision']:10} {entry['rule']}"
            )
        answer = input("\nRun WS1-WS4 on this bed? [Y/n] ").strip().lower()
        if answer not in {"", "y", "yes"}:
            print(f"Stopped. The bed is in {bed_dir}; edit it and run `python3 run.py` again.")
            return 0

    print("Running WS1-WS4 ...")
    try:
        result = run_all(
            root,
            accepted=True,
            cap_usd=args.cap_usd,
            model_names=[primary_name] if primary_name else None,
            test_model_names=None,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("The failed run is kept under results/.", file=sys.stderr)
        return 1

    summary = result["summary"]
    best = result["best_context"]
    runs = summary.get("runs", [])
    best_runs = [entry for entry in runs if entry.get("phase") == "ws2" and entry.get("context") == best]
    correct = sum(float(entry.get("correct_rate") or 0) * float(entry.get("n_cases") or 0) for entry in best_runs)
    n_cases = sum(float(entry.get("n_cases") or 0) for entry in best_runs)
    cost = sum(float(entry.get("cost_usd") or 0) for entry in runs)
    tokens = sum(
        (float(entry.get("tokens_in_mean") or 0) + float(entry.get("tokens_out_mean") or 0))
        * float(entry.get("n_cases") or 0)
        for entry in runs
    )

    print()
    print("RESULT")
    print(f"1. Best context: {best} — {correct:.0f}/{n_cases:.0f} correct")
    print(f"2. Cost: ${cost:.4f} — {tokens:.0f} tokens — {len(runs)} runs")
    print(f"3. Story: {result.get('story', result['report'])}")
    print(f"   Metrics report: {result['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
