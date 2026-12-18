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
import os
import sys
from pathlib import Path

from oic_bench.generate_bed import generate_bed
from oic_bench.runner import run_all
from oic_bench.setup_wizard import run_setup
from oic_bench.workspace import init_workspace

PROVIDERS = {
    "1": "openai-compatible",
    "2": "watsonx",
    "3": "ollama",
    "curvebender": "openai-compatible",
    "curvebe": "openai-compatible",
    "openai-compatible": "openai-compatible",
    "openai": "openai-compatible",
    "watsonx": "watsonx",
    "ollama": "ollama",
}

DEFAULT_MODELS = {
    "openai-compatible": "",
    "watsonx": "meta-llama/llama-3-3-70b-instruct",
    "ollama": "granite4.1:8b",
}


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
    parser.add_argument("--workspace", default=".", help="where to put data/ and results/")
    parser.add_argument("--description", help="use case in one paragraph")
    parser.add_argument("--provider", help="curvebender | watsonx | ollama")
    parser.add_argument("--model", help="model id")
    parser.add_argument("--url", help="base URL for an OpenAI-compatible endpoint")
    parser.add_argument("--key-env", help="environment variable that holds the key")
    parser.add_argument("--project", help="watsonx project id")
    parser.add_argument("--yes", action="store_true", help="no prompts; all values must be flags")
    parser.add_argument("--skip-verify", action="store_true", help="save the model without a probe")
    args = parser.parse_args(argv)

    root = Path(args.workspace).expanduser().resolve()
    interactive = sys.stdin.isatty() and not args.yes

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
        print("2/3  Provider")
        print("     1. IBM CurveBend / OpenAI-compatible")
        print("     2. IBM watsonx")
        print("     3. Local Ollama")
        provider_raw = _ask("     choice", "1")
    provider = _provider(provider_raw)
    if provider is None:
        print(f"unknown provider: {provider_raw}", file=sys.stderr)
        return 2

    url = args.url
    key_env = args.key_env
    project = args.project
    credential: str | None = None

    if provider == "openai-compatible":
        if not url:
            if not interactive:
                print("missing --url", file=sys.stderr)
                return 2
            url = _ask("     Base URL (ends before /chat/completions)")
        key_env = key_env or "CURVEBENDER_API_KEY"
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
        default = DEFAULT_MODELS[provider]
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

    print("Running WS1-WS4 ...")
    try:
        result = run_all(root, accepted=True)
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
