#!/usr/bin/env python3
"""OIC team entrypoint: three answers, then WS1-WS4 and the report.

    python3 run.py

It asks for (1) the use case, (2) the provider and API key, (3) the model.
Then it builds the frozen bed, runs WS1-WS4, writes workspace/reports/report.html
and prints three results: best context, cost, report path.

On a later run the saved use case, key and models are offered as defaults,
the bed already in workspace/data/ is reused, and the WS4 models stay
configured.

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
    save_model_configs,
)
from oic_bench.bed import answer_key, load_cases, load_policy
from oic_bench.generate_bed import generate_bed
from oic_bench.runner import run_all
from oic_bench.setup_wizard import (
    CURVEBEND_DEFAULT_MODEL,
    CURVEBEND_URL,
    run_setup,
    save_credential,
)
from oic_bench.util import load_dotenv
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
    "watsonx": "",
    "ollama": "granite4.1:8b",
}

NO_KEY_GUIDE = """\
No model key yet?
  1. IBM CurveBend: ask the OIC team for a key; set CURVEBENDER_API_KEY, or paste it when asked.
  2. IBM watsonx.ai: you need an IBM Cloud API key and a watsonx.ai project id.
     - API key: IBM Cloud -> Manage -> Access (IAM) -> API keys.
     - Project: watsonx.ai -> Projects -> open or create a project; copy its project id.
     Choose 2, then select one or more models from your project. No local model is needed.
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

SAFE_ENV_KEYS = (
    "CURVEBENDER_API_KEY",
    "OPENAI_API_KEY",
    "WATSONX_APIKEY",
    "WATSONX_PROJECT",
    "WATSONX_PROJECT_ID",
    "WATSONX_URL",
)


def _load_workspace_env(root: Path, extra: list[str | None] | None = None) -> None:
    """Load saved credentials from .env without printing them.

    The shell wins: a variable already set is not replaced. The file is
    gitignored and was written by this script on an earlier run.
    """
    values = load_dotenv(root / ".env")
    names = set(SAFE_ENV_KEYS)
    names.update(name for name in (extra or []) if name)
    for name in sorted(names):
        value = values.get(name)
        if value and not os.environ.get(name):
            os.environ[name] = value


def _read_use_case(root: Path) -> str:
    """The description saved in USE_CASE.md, as one paragraph."""
    path = root / "USE_CASE.md"
    if not path.is_file():
        return ""
    paragraph: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped:
            if paragraph:
                break
            continue
        if stripped.startswith("#"):
            continue
        paragraph.append(stripped)
    return " ".join(paragraph).strip()


def _provider_from_config(config: dict[str, object] | None) -> str:
    """The provider menu name that matches a saved primary model."""
    if not config:
        return ""
    backend = str(config.get("backend", ""))
    if backend == "watsonx":
        return "watsonx"
    if backend == "ollama":
        return "ollama"
    if backend == "openai_compatible":
        label = str(config.get("label", "")).lower()
        return "curvebend" if label.startswith("curvebend:") else "openai-compatible"
    return ""


def _discover_models(url: str, key_env: str) -> list[str]:
    """List the provider's chat models from the key alone."""
    key = os.environ.get(key_env, "")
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


WATSONX_NON_DECISION = (
    "embedding",
    "embed",
    "rerank",
    "rtrvr",
    "slate",
    "e5",
    "ttm",
    "-base",
    "gptq",
    "minilm",
    "sentence-transformers",
    "bge",
    "gte",
)


def _is_watsonx_decision_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(word in lowered for word in WATSONX_NON_DECISION)


def _list_watsonx_models(url: str, key_env: str, project: str) -> list[str]:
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
    return [model_id for model_id in ids if _is_watsonx_decision_model(model_id)]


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


def _watsonx_primary_and_sweep(
    selection: str, available: list[str]
) -> tuple[str, list[str]]:
    """The first selected watsonx model is the primary; the rest are the WS4 sweep."""
    picked = _resolve_watsonx_models(selection, available)
    if not picked:
        return "", []
    return picked[0], picked[1:]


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
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Ask three things, then build and run the OIC context study.",
    )
    parser.add_argument(
        "--workspace",
        default="workspace",
        help="where to put data/, results/ and reports/ (default: ./workspace)",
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
    args = parser.parse_args(argv)

    root = Path(args.workspace).expanduser().resolve()
    interactive = sys.stdin.isatty() and not args.yes
    existing_models = load_model_configs(root) if (root / "models.json").is_file() else []
    existing_primary = next(
        (item for item in existing_models if str(item.get("backend")) != "stub"),
        None,
    )
    saved_key_envs = [
        str(item.get("key_env") or "") for item in existing_models if item.get("key_env")
    ]
    _load_workspace_env(
        root, [args.key_env, args.watsonx_key_env, *saved_key_envs]
    )
    preserve_models = bool(existing_primary)
    saved_description = _read_use_case(root)
    bed_exists = (root / "data" / "policy.json").is_file() and any(
        (root / "data" / "cases").glob("*.json")
    )

    # 1/3 — the use case
    description = args.description
    if not description:
        if saved_description:
            if interactive:
                description = _ask(
                    "1/3  Use case in one paragraph (Enter keeps the saved one)",
                    saved_description,
                )
            else:
                description = saved_description
        elif not interactive:
            print("missing --description", file=sys.stderr)
            return 2
        else:
            description = _ask("1/3  Use case in one paragraph (decision, domain, evidence)")
    if not description.strip():
        print("the use case cannot be empty", file=sys.stderr)
        return 2
    if (
        bed_exists
        and saved_description
        and description.strip() != saved_description.strip()
    ):
        print(
            "This workspace already has a bed; it is reused. Use a new --workspace "
            "to generate a bed from a different use case.",
            file=sys.stderr,
        )

    init_workspace(root, demo=False)

    # 2/3 — provider and credential
    existing_provider = _provider_from_config(existing_primary) if existing_primary else ""
    provider_raw = args.provider
    if not provider_raw and existing_provider and not interactive:
        provider_raw = existing_provider
    if not provider_raw:
        if not interactive:
            print("missing --provider", file=sys.stderr)
            return 2
        default_choice = {
            "curvebend": "1",
            "watsonx": "2",
            "openai-compatible": "3",
            "ollama": "4",
        }.get(existing_provider, "1")
        while True:
            print("2/3  Provider")
            print("     1. IBM CurveBend (key only)")
            print("     2. IBM watsonx.ai — only watsonx models (no local model)")
            print("     3. Another OpenAI-compatible endpoint")
            print("     4. Local Ollama")
            print("     5. I do not have a key yet; show the options")
            provider_raw = _ask("     choice", default_choice)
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

    reuse_existing = bool(existing_primary) and existing_provider == provider
    url = args.url or (
        str(existing_primary.get("base_url") or existing_primary.get("url") or "")
        if reuse_existing and existing_primary
        else ""
    ) or None
    key_env = args.key_env or (
        str(existing_primary.get("key_env") or "")
        if reuse_existing and existing_primary
        else ""
    ) or None
    project = args.project or (
        str(existing_primary.get("project") or "")
        if reuse_existing and existing_primary
        else ""
    ) or None
    default_model = (
        str(existing_primary.get("model") or "")
        if reuse_existing and existing_primary
        else ""
    )
    credential: str | None = None
    preferred_model = ""

    if provider == "curvebend":
        # The colleague has a key, not our wrapper script: the endpoint and the
        # default model are built in, and the model list comes from the key.
        url = url or CURVEBEND_URL
        key_env = key_env or "CURVEBENDER_API_KEY"
        if not os.environ.get(key_env):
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
        ids = _discover_models(url, key_env)
        preferred_model = _pick_default(ids)
        if ids:
            print(f"     models available: {', '.join(ids[:8])}")
    elif provider == "openai-compatible":
        if not url:
            if not interactive:
                print("missing --url", file=sys.stderr)
                return 2
            url = _ask("     Base URL (ends before /chat/completions)")
        key_env = key_env or "OPENAI_API_KEY"
        if not os.environ.get(key_env):
            if not interactive:
                print(f"missing credential: set {key_env}", file=sys.stderr)
                return 2
            credential = getpass.getpass(f"     {key_env}: ").strip()
            if credential:
                os.environ[key_env] = credential
    elif provider == "watsonx":
        project = project or os.environ.get("WATSONX_PROJECT_ID")
        if not project:
            if not interactive:
                print("missing --project (or WATSONX_PROJECT_ID)", file=sys.stderr)
                return 2
            project = _ask("     Project id")
        key_env = key_env or "WATSONX_APIKEY"
        if not os.environ.get(key_env):
            if not interactive:
                print(f"missing credential: set {key_env}", file=sys.stderr)
                return 2
            credential = getpass.getpass(f"     {key_env}: ").strip()
            if credential:
                os.environ[key_env] = credential
        url = url or "https://us-south.ml.cloud.ibm.com"
    else:
        url = url or "http://localhost:11434"

    # 3/3 — the model
    preselected_test_models: list[str] = []
    model = args.model
    if not model and provider == "watsonx" and interactive:
        available = _list_watsonx_models(url, key_env, project)
        if available:
            print("     watsonx text models in your project:")
            for index, model_id in enumerate(available, 1):
                print(f"       {index}. {model_id}")
            suffix = f" [{default_model}]" if default_model else ""
            chosen = input(
                f"     3/3  Model number or id, one or more, comma-separated{suffix}: "
            ).strip()
            if not chosen and default_model:
                model = default_model
            else:
                model, preselected_test_models = _watsonx_primary_and_sweep(
                    chosen, available
                )
        else:
            print(
                "     could not list the project's models; type the id.",
                file=sys.stderr,
            )
    if not model:
        default = default_model or preferred_model or DEFAULT_MODELS[provider]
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
            preserve_models=preserve_models,
            skip_verify=args.skip_verify,
            yes=True,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    primary_name = str((setup.get("config") or {}).get("name", ""))
    test_models = [str(item) for item in (args.watsonx_test_model or [])]
    for candidate in preselected_test_models:
        if candidate not in test_models:
            test_models.append(candidate)
    existing_ws4 = [
        item
        for item in load_model_configs(root)
        if str(item.get("backend")) == "watsonx"
        and str(item.get("name")) != primary_name
    ]
    watsonx_url = (
        args.watsonx_url
        or os.environ.get("WATSONX_URL")
        or (str(existing_ws4[0].get("url") or "") if existing_ws4 else "")
        or (url if provider == "watsonx" and url else "")
        or "https://us-south.ml.cloud.ibm.com"
    )
    watsonx_key_env = (
        args.watsonx_key_env
        or (str(existing_ws4[0].get("key_env") or "") if existing_ws4 else "")
        or (key_env if provider == "watsonx" and key_env else "")
        or "WATSONX_APIKEY"
    )
    watsonx_project = (
        args.watsonx_project
        or os.environ.get("WATSONX_PROJECT_ID")
        or (str(existing_ws4[0].get("project") or "") if existing_ws4 else "")
        or (project if provider == "watsonx" and project else "")
    )
    if interactive and not (provider == "watsonx" and preselected_test_models):
        answer = input(
            "\n4/4  Add or replace IBM watsonx.ai models to the WS4 sweep? [y/N] "
        ).strip().lower()
        if answer in {"y", "yes"}:
            if not watsonx_project or not os.environ.get(watsonx_key_env):
                print(WATSONX_GUIDE)
            if not watsonx_project:
                watsonx_project = input("     watsonx project id: ").strip()
            if watsonx_project:
                save_credential(root, "WATSONX_PROJECT_ID", watsonx_project)
            if not os.environ.get(watsonx_key_env):
                watsonx_credential = getpass.getpass(f"     {watsonx_key_env}: ").strip()
                if watsonx_credential:
                    save_credential(root, watsonx_key_env, watsonx_credential)
            if watsonx_project and os.environ.get(watsonx_key_env):
                available = _list_watsonx_models(
                    watsonx_url, watsonx_key_env, watsonx_project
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
        elif existing_ws4:
            print(
                "     watsonx models kept for WS4: "
                + ", ".join(str(item.get("name")) for item in existing_ws4)
            )
    if test_models:
        if not watsonx_project and interactive:
            watsonx_project = input("     watsonx project id: ").strip()
            if watsonx_project:
                save_credential(root, "WATSONX_PROJECT_ID", watsonx_project)
        if not watsonx_project:
            print("watsonx models skipped: project id missing", file=sys.stderr)
            test_models = []
        if test_models and not os.environ.get(watsonx_key_env):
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
                )._token()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"watsonx models skipped: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                test_models = []
        if test_models:
            configs = [
                item
                for item in load_model_configs(root)
                if not (
                    str(item.get("backend")) == "watsonx"
                    and str(item.get("name")) != primary_name
                )
            ]
            names = {str(item.get("name")) for item in configs}
            for entry in _watsonx_entries(
                test_models, watsonx_url, watsonx_key_env, watsonx_project
            ):
                if entry["name"] not in names:
                    configs.append(entry)
            save_model_configs(root, configs)
            print(f"     watsonx models added for WS4: {', '.join(test_models)}")

    cases = list((root / "data" / "cases").glob("*.json"))
    if not (root / "data" / "policy.json").is_file() or not cases:
        print("Building the bed from the description ...")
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
                "Use a stronger model, or put data/cases/*.json and data/policy.json in place and rerun.",
                file=sys.stderr,
            )
            return 1

    cases = load_cases(root / "data")
    policy = load_policy(root / "data")
    key = answer_key(cases, policy)
    if interactive:
        print("\nGenerated bed — review the data and the rules before the test:")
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
            print(
                "Stopped. The bed is in the workspace's data/; edit it and run "
                "`python3 run.py` again."
            )
            print(
                "Your use case, key and models are saved; press Enter at the prompts to reuse them."
            )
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
