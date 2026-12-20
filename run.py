#!/usr/bin/env python3
"""OIC team entrypoint: three answers, then WS1-WS4 and the report.

    python3 run.py

It asks for (1) the use case, (2) the provider and API key, (3) the model.
Then it builds the frozen bed, runs WS1-WS4, writes reports/report.html and
prints three results: best context, cost, report path.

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
    watsonx_text_model_ids,
)
from oic_bench.bed import answer_key, load_cases, load_policy
from oic_bench.design import DesignRefused, describe, prompt_design, resolve_design
from oic_bench.backends import BudgetExceeded
from oic_bench.generate_bed import generate_bed
from oic_bench.groups import GROUPS, prompt_groups
from oic_bench.runner import run_all
from oic_bench.setup_wizard import (
    CURVEBEND_DEFAULT_MODEL,
    CURVEBEND_URL,
    run_setup,
    save_credential,
)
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


def _list_watsonx_models(url: str, key_env: str, project: str) -> list[str]:
    """List the text models of the member's project, from the member's key.

    Nothing is assumed about the project: the list comes from
    /ml/v1/foundation_model_specs. A model is listed only when its ``functions``
    include text_chat or text_generation; the name alone is not evidence that a
    text endpoint exists (base-only models have a chat-like name too).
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
    return watsonx_text_model_ids(data)


def _watsonx_entries(
    models: list[str], url: str, key_env: str, project: str
) -> list[dict[str, str]]:
    return [
        {
            "name": f"watsonx-{model}",
            "backend": "watsonx",
            "group": "watsonx",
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


def _headline_counts(entries: list[dict]) -> tuple[int, int]:
    """Correct answers over measured cases, never rate x executed rows."""
    correct = sum(int(entry.get("correct_count") or 0) for entry in entries)
    measured = 0
    for entry in entries:
        value = entry.get("measured_cases")
        measured += int(value if value is not None else entry.get("n_cases") or 0)
    return correct, measured


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Ask three things, then build and run the OIC context study.",
    )
    parser.add_argument("--workspace", default="workspace", help="where to put data/, results/ and reports/ (default: ./workspace)")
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
        "--timeout",
        type=float,
        default=None,
        help="per-request provider timeout in seconds (overrides models.json)",
    )
    parser.add_argument("--cases", type=int, default=6, help="number of cases in a generated bed (default 6)")
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="temperature-0 repetitions per case (pilot 1-5; main 1 + technical subset)",
    )
    parser.add_argument(
        "--watsonx-test-model",
        action="append",
        dest="watsonx_test_model",
        help="add a watsonx model to the WS4 sweep (repeatable)",
    )
    parser.add_argument("--watsonx-project")
    parser.add_argument("--watsonx-key-env")
    parser.add_argument("--watsonx-url")
    parser.add_argument(
        "--group",
        action="append",
        dest="groups",
        choices=list(GROUPS),
        help="enable a test-model group (repeatable): local, curvebend, watsonx",
    )
    parser.add_argument(
        "--no-group",
        action="append",
        dest="disabled_groups",
        choices=list(GROUPS),
        help="disable a test-model group (repeatable); a disabled group needs no key",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="with --full, run this deterministic fraction of the matrix (default 1.0)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="run every context x topology x selected model instead of ws2 -> ws4",
    )
    parser.add_argument(
        "--design",
        choices=["pilot", "main"],
        help="design profile: pilot/exploratory (default) or main/confirmatory",
    )
    parser.add_argument(
        "--force-main",
        action="store_true",
        help="run main with unmet preconditions and label it exactly so",
    )
    args = parser.parse_args(argv)

    root = Path(args.workspace).expanduser().resolve()
    interactive = sys.stdin.isatty() and not args.yes
    design = args.design
    if design is None:
        design = prompt_design() if interactive else "pilot"

    # 1/3 — the use case
    description = args.description
    if not description:
        if not interactive:
            print("missing --description", file=sys.stderr)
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

    url = args.url
    key_env = args.key_env
    project = args.project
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
        url = url or "https://us-south.ml.cloud.ibm.com"
    else:
        url = url or "http://localhost:11434"

    # 3/3 — the model
    model = args.model
    if not model:
        default = preferred_model or DEFAULT_MODELS[provider]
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
            preserve_models=(root / "models.json").is_file(),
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
        or os.environ.get("WATSONX_URL")
        or "https://us-south.ml.cloud.ibm.com"
    )
    watsonx_key_env = args.watsonx_key_env or "WATSONX_APIKEY"
    watsonx_project = args.watsonx_project or os.environ.get("WATSONX_PROJECT_ID")
    if interactive and provider != "watsonx":
        answer = input(
            "\n4/4  Add IBM watsonx.ai models to the WS4 sweep? [y/N] "
        ).strip().lower()
        if answer in {"y", "yes"}:
            if not watsonx_project or not os.environ.get(watsonx_key_env):
                print(WATSONX_GUIDE)
            if not watsonx_project:
                watsonx_project = input("     watsonx project id: ").strip()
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
    if test_models:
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
            configs = load_model_configs(root)
            names = {str(item.get("name")) for item in configs}
            for entry in _watsonx_entries(
                test_models, watsonx_url, watsonx_key_env, watsonx_project
            ):
                if entry["name"] not in names:
                    configs.append(entry)
            save_model_configs(root, configs)
            print(f"     watsonx models added for WS4: {', '.join(test_models)}")

    groups = args.groups
    disabled_groups = args.disabled_groups
    if interactive and groups is None and disabled_groups is None:
        print("\nTest-model groups (each can be on or off; disabled needs no key):")
        groups = prompt_groups()

    cases = list((root / "data" / "cases").glob("*.json"))
    if not (root / "data" / "policy.json").is_file() or not cases:
        print("Building the bed from the description ...")
        try:
            generated = generate_bed(
                root,
                description,
                model_name=setup["config"]["name"],
                replace=True,
                case_count=args.cases,
                cap_usd=args.cap_usd,
            )
        except BudgetExceeded as exc:
            print(f"bed generation hit the cost cap: {exc}", file=sys.stderr)
            print("Raise --cap-usd or use a cheaper model; no bed was written.", file=sys.stderr)
            return 1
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
            print("Stopped. The bed is in data/; edit it and run `python3 run.py` again.")
            return 0

    try:
        design_info = resolve_design(
            root,
            design,
            force=args.force_main,
            repeats=args.repeats,
            cases=cases,
            model_configs=load_model_configs(root),
        )
    except DesignRefused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(describe(design_info))

    print("Running WS1-WS4 ...")
    try:
        result = run_all(
            root,
            accepted=True,
            cap_usd=args.cap_usd,
            model_names=[primary_name] if primary_name else None,
            test_model_names=None,
            full=args.full,
            fraction=args.fraction,
            groups=groups,
            disabled_groups=disabled_groups,
            design=design_info["profile"],
            force_main=args.force_main,
            timeout=args.timeout,
            repeats=args.repeats,
        )
    except DesignRefused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("The failed run is kept under results/.", file=sys.stderr)
        return 1

    summary = result["summary"]
    best = result["best_context"]
    runs = summary.get("runs", [])
    best_runs = [entry for entry in runs if entry.get("phase") == "ws2" and entry.get("context") == best]
    correct, n_cases = _headline_counts(best_runs)
    cost = sum(float(entry.get("cost_usd") or 0) for entry in runs)
    tokens = sum(
        (float(entry.get("tokens_in_mean") or 0) + float(entry.get("tokens_out_mean") or 0))
        * float(entry.get("measured_cases") or 0)
        for entry in runs
    )

    print()
    print("RESULT")
    print(f"0. Design: {result.get('design', {}).get('status', design_info['status'])}")
    measured = f"{correct}/{n_cases} correct" if n_cases else "not measured"
    print(f"1. Best context: {best} — {measured}")
    print(f"2. Cost: ${cost:.4f} — {tokens:.0f} tokens — {len(runs)} runs")
    print(f"3. Story: {result.get('story', result['report'])}")
    print(f"   Metrics report: {result['report']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
