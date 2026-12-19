"""Command-line surface. Works with flags or interactively on a TTY."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__
from .backends import (
    STUB_LABEL,
    BudgetExceeded,
    load_model_configs,
    models_path,
    probe_models,
    save_model_configs,
)
from .bed import BedError, load_policy
from .design import describe, prompt_design, record_design, resolve_design
from .prereg import write_prereg
from .report import write_report
from .runner import (
    DEFAULT_CAP_USD,
    run_ablation,
    run_all,
    run_full,
    run_placebo,
    run_ws1,
    run_ws2,
    run_ws3,
    run_ws4,
)
from .generate_bed import generate_bed
from .groups import GROUPS, prompt_groups
from .scoring import score_all
from .setup_wizard import run_setup
from .util import read_json
from .workspace import bed_build, bed_test, init_workspace


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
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
        help="deterministic fraction of the full matrix when --full is set (0 < fraction <= 1)",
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="oic-bench",
        description="Measure whether context engineering changes agent decisions.",
    )
    parser.add_argument("--workspace", default=".", help="workspace directory (default: .)")
    parser.add_argument("--version", action="version", version=f"oic-bench {__version__}")
    sub = parser.add_subparsers(dest="command")

    init = sub.add_parser("init", help="scaffold data/, results/, reports/ and prereg/")
    init.add_argument("--force", action="store_true", help="overwrite bundled bed files")

    setup = sub.add_parser(
        "setup",
        help="ask for the use case, provider and credential, verify and save",
    )
    setup.add_argument("--description", help="use case in one paragraph")
    setup.add_argument(
        "--provider",
        choices=["curvebend", "ollama", "watsonx", "openai-compatible", "skip"],
    )
    setup.add_argument("--model")
    setup.add_argument("--url")
    setup.add_argument("--key-env")
    setup.add_argument("--project")
    setup.add_argument("--keep-stub", action="store_true")
    setup.add_argument("--skip-verify", action="store_true")
    setup.add_argument("--generate-bed", action="store_true", help="generate the bed from the description")
    setup.add_argument("--yes", action="store_true", help="non-interactive defaults")

    models = sub.add_parser("models", help="list or add model backends")
    models_sub = models.add_subparsers(dest="models_command")
    models_list = models_sub.add_parser("list", help="probe and list backends")
    models_list.add_argument("--json", action="store_true", help="print JSON")
    models_add = models_sub.add_parser("add", help="add a backend")
    models_add.add_argument("--local", metavar="OLLAMA:MODEL", help="e.g. ollama:llama3.1")
    models_add.add_argument("--watsonx", action="store_true", help="add a watsonx backend")
    models_add.add_argument("--openai-compatible", metavar="BASE_URL", help="add an OpenAI-compatible backend")
    models_add.add_argument("--key-env", help="environment variable that holds the credential")
    models_add.add_argument("--project", help="watsonx project id")
    models_add.add_argument("--url", help="watsonx endpoint")
    models_add.add_argument("--name", help="local name for this model configuration")
    models_add.add_argument("--model", help="provider model id")
    models_add.add_argument("--pull", action="store_true", help="ask Ollama to pull a missing local model")

    bed = sub.add_parser("bed", help="build or test the frozen bed")
    bed_sub = bed.add_subparsers(dest="bed_command")
    bed_sub.add_parser("build", help="validate and build derived wiki/graph/rules")
    bed_sub.add_parser("test", help="self-tests for as-of and permitted views")
    bed_generate = bed_sub.add_parser(
        "generate", help="generate a bed from a use-case description"
    )
    bed_generate.add_argument("--description", help="use case; defaults to USE_CASE.md")
    bed_generate.add_argument("--model", help="registered model name to use")
    bed_generate.add_argument(
        "--actions",
        type=int,
        choices=[2, 3, 4, 5],
        help="declared action count (default: the use case decides; three is the usual)",
    )
    bed_generate.add_argument("--attempts", type=int, default=3)
    bed_generate.add_argument("--cap-usd", type=float, default=DEFAULT_CAP_USD)
    bed_generate.add_argument(
        "--cases", type=int, default=6, help="number of cases to generate (default 6)"
    )
    bed_generate.add_argument(
        "--replace",
        action="store_true",
        default=True,
        help="replace existing case files (default; use --no-replace to keep them)",
    )
    bed_generate.add_argument("--no-replace", dest="replace", action="store_false")

    prereg = sub.add_parser("prereg", help="write a pre-registration")
    prereg_sub = prereg.add_subparsers(dest="prereg_command")
    prereg_write = prereg_sub.add_parser("write", help="write a pre-registration file")
    prereg_write.add_argument("--phase", required=True)
    prereg_write.add_argument("--hypothesis", required=True)
    prereg_write.add_argument("--expect", required=True)
    prereg_write.add_argument("--metric", default="correct")

    run = sub.add_parser("run", help="run a phase")
    run.add_argument(
        "phase", choices=["ws1", "ws2", "ws3", "ws4", "full", "ablation", "placebo"]
    )
    run.add_argument("--model", action="append", dest="models", help="model name (repeatable)")
    run.add_argument("--context", help="context for ws3/ws4")
    run.add_argument("--repeats", type=int, default=1, help="temperature-0 repetitions per case")
    run.add_argument("--cap-usd", type=float, default=DEFAULT_CAP_USD, help="hard cost cap per process")
    run.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="per-request provider timeout in seconds (overrides models.json)",
    )
    run.add_argument("--yes", action="store_true", help="accept default pre-registration")
    _add_selection_args(run)

    score = sub.add_parser("score", help="score all runs into summary.csv and summary.json")
    score.add_argument("--key-sensitivity", action="store_true", help="include perturbed-key rescoring")

    report = sub.add_parser("report", help="generate the report")
    report_sub = report.add_subparsers(dest="report_command")
    report_html = report_sub.add_parser("html", help="write reports/report.html")
    report_html.add_argument("--out", help="also copy the report to this path")

    all_cmd = sub.add_parser("all", help="ws2 -> ws4, ablation, placebo, score and report")
    all_cmd.add_argument("--yes", action="store_true", help="auto-write pre-registrations")
    all_cmd.add_argument("--repeats", type=int, default=1)
    all_cmd.add_argument("--cap-usd", type=float, default=DEFAULT_CAP_USD)
    all_cmd.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="per-request provider timeout in seconds (overrides models.json)",
    )
    all_cmd.add_argument("--model", action="append", dest="models")
    all_cmd.add_argument(
        "--full",
        action="store_true",
        help="run every context x every topology x every model (the full matrix)",
    )
    _add_selection_args(all_cmd)

    return parser


def _workspace(args: argparse.Namespace) -> Path:
    return Path(args.workspace).expanduser().resolve()


def _print_manifests(manifests: list[dict[str, Any]]) -> None:
    for manifest in manifests:
        if manifest.get("phase") == "ws1":
            print(
                f"{manifest['run_id']}  {manifest['status']:6}  WS1 bed  "
                f"cases={manifest.get('case_count')} "
                f"checks={manifest.get('checks_passed')}/{manifest.get('checks_total')} "
                f"agreement={manifest.get('agreement_rate')}"
            )
            continue
        print(
            f"{manifest['run_id']}  {manifest['status']:6}  "
            f"{manifest['context']:22} {manifest['topology']:14} "
            f"cases={manifest['case_count']} cost=${float(manifest['cost_usd']):.4f}"
        )


def cmd_init(args: argparse.Namespace) -> int:
    paths = init_workspace(_workspace(args), force=args.force)
    print("workspace ready:")
    for key in ("data", "cases", "policy", "results", "reports", "prereg"):
        print(f"  {key}: {paths[key]}")
    return 0


def _ollama_names(base_url: str) -> list[str]:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=3) as response:
            data = json.loads(response.read().decode("utf-8"))
        return [str(item.get("name")) for item in data.get("models", [])]
    except (OSError, urllib.error.URLError, ValueError):
        return []


def _ollama_pull(base_url: str, model: str) -> bool:
    try:
        body = json.dumps({"name": model, "stream": False}).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/pull", data=body, method="POST"
        )
        request.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def cmd_setup(args: argparse.Namespace) -> int:
    root = _workspace(args)
    try:
        result = run_setup(
            root,
            description=args.description,
            provider=args.provider,
            model=args.model,
            url=args.url,
            key_env=args.key_env,
            project=args.project,
            keep_stub=args.keep_stub,
            skip_verify=args.skip_verify,
            yes=args.yes,
        )
    except RuntimeError as exc:
        print(f"setup stopped: {exc}", file=sys.stderr)
        return 1
    if result.get("config"):
        print(f"provider: {result['provider']}")
        print(f"model: {result['config']['name']}")
        print(f"credential file: {result['env']} (gitignored)")
    else:
        print("provider: skipped")

    description = result.get("description")
    should_generate = bool(description and result.get("config"))
    if should_generate and not args.generate_bed and sys.stdin.isatty() and not args.yes:
        answer = input("Generate the bed from the description now? [Y/n] ").strip().lower()
        should_generate = answer in {"", "y", "yes"}
    if should_generate:
        print("generating the bed from the description ...")
        generated = generate_bed(
            root,
            description,
            model_name=result["config"]["name"],
            replace=True,
        )
        if not generated.get("ok"):
            print("bed generation failed:", file=sys.stderr)
            for problem in generated.get("errors", []):
                print(f"  - {problem}", file=sys.stderr)
            print("the workspace is intact; fix the description or the model and retry.", file=sys.stderr)
            return 1
        print(f"bed generated: {generated['cases']} cases, {generated['attempts']} attempt(s)")
    print("next: `oic-bench bed build`, `oic-bench bed test`, then `oic-bench all --full`")
    return 0


def cmd_models_list(args: argparse.Namespace) -> int:
    report = probe_models(_workspace(args))
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"{'name':18} {'backend':18} {'model':28} available")
    for item in report:
        print(
            f"{str(item.get('name')):18} {str(item.get('backend')):18} "
            f"{str(item.get('model')):28} {item.get('available')}"
        )
    return 0


def cmd_models_add(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    if not models_path(workspace).is_file():
        init_workspace(workspace)
    configs = load_model_configs(workspace)
    if args.local:
        if ":" not in args.local:
            raise ValueError("--local expects ollama:<model>")
        provider, model = args.local.split(":", 1)
        if provider != "ollama":
            raise ValueError("only ollama:<model> is supported for --local")
        base_url = "http://localhost:11434"
        names = _ollama_names(base_url)
        available = model in names
        if not available and args.pull:
            available = _ollama_pull(base_url, model)
        config = {
            "name": args.name or f"ollama-{model}",
            "backend": "ollama",
            "group": "local",
            "model": model,
            "base_url": base_url,
            "label": f"ollama:{model}",
            "available_at_add": available,
        }
    elif args.watsonx:
        model = args.model or "ibm/granite-3-8b-instruct"
        config = {
            "name": args.name or f"watsonx-{model.split('/')[-1]}",
            "backend": "watsonx",
            "group": "watsonx",
            "model": model,
            "key_env": args.key_env or "WATSONX_APIKEY",
            "project": args.project or "",
            "url": args.url or "https://us-south.ml.cloud.ibm.com",
            "label": f"watsonx:{model}",
        }
    elif args.openai_compatible:
        model = args.model or "gpt-4o-mini"
        config = {
            "name": args.name or f"openai-{model}",
            "backend": "openai_compatible",
            "group": "curvebend",
            "model": model,
            "base_url": args.openai_compatible,
            "key_env": args.key_env or "OPENAI_API_KEY",
            "label": f"openai-compatible:{model}",
        }
    else:
        raise ValueError("choose --local, --watsonx or --openai-compatible")
    configs = [item for item in configs if item.get("name") != config["name"]]
    configs.append(config)
    save_model_configs(workspace, configs)
    print(f"added model configuration: {config['name']} ({config['backend']})")
    if config.get("backend") in {"watsonx", "openai_compatible"}:
        print(f"credential is read only from environment variable {config.get('key_env')}")
    return 0


def cmd_bed(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    if args.bed_command == "build":
        result = bed_build(workspace)
        print(
            f"bed build: ok, {result['cases']} cases, key {result['key_status']}, "
            f"blind agreement {result['agreement_rate']:.2%}"
        )
        print(f"derived files: {result['derived']}")
        return 0
    if args.bed_command == "test":
        result = bed_test(workspace)
        print(f"bed test: {result['passed']}/{result['total']} checks passed")
        for problem in result["problems"]:
            print(f"  FAIL {problem}")
        return 0 if result["ok"] else 1
    if args.bed_command == "generate":
        description = args.description
        if not description:
            use_case = workspace / "USE_CASE.md"
            if use_case.is_file():
                description = use_case.read_text(encoding="utf-8")
            else:
                raise ValueError("bed generate needs --description or a USE_CASE.md")
        generated = generate_bed(
            workspace,
            description,
            model_name=args.model,
            attempts=args.attempts,
            cap_usd=args.cap_usd,
            replace=args.replace,
            case_count=args.cases,
            action_count=args.actions,
        )
        if not generated.get("ok"):
            print("bed generation failed:", file=sys.stderr)
            for problem in generated.get("errors", []):
                print(f"  - {problem}", file=sys.stderr)
            return 1
        print(f"bed generated: {generated['cases']} cases, {generated['attempts']} attempt(s)")
        return 0
    raise ValueError("use bed build, bed test or bed generate")


def cmd_prereg(args: argparse.Namespace) -> int:
    if args.prereg_command != "write":
        raise ValueError("use prereg write")
    record = write_prereg(
        _workspace(args), args.phase, args.hypothesis, args.expect, args.metric
    )
    print(f"pre-registration {args.phase}: {record['status']}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    groups = getattr(args, "groups", None)
    disabled_groups = getattr(args, "disabled_groups", None)
    fraction = getattr(args, "fraction", 1.0)
    timeout = getattr(args, "timeout", None)
    design_info = resolve_design(
        workspace,
        getattr(args, "design", None) or "pilot",
        force=bool(getattr(args, "force_main", False)),
        repeats=args.repeats,
    )
    print(describe(design_info))
    manifests: list[dict] = []
    try:
        if args.phase == "ws1":
            manifests = [run_ws1(workspace)]
        elif args.phase == "ws2":
            manifests = run_ws2(
                workspace,
                args.models,
                args.repeats,
                args.cap_usd,
                groups=groups,
                disabled_groups=disabled_groups,
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        elif args.phase == "full":
            manifests = run_full(
                workspace,
                args.models,
                args.context,
                args.repeats,
                args.cap_usd,
                groups=groups,
                disabled_groups=disabled_groups,
                fraction=fraction,
                topologies=design_info["topologies"],
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        elif args.phase == "ws3":
            manifests = run_ws3(
                workspace,
                args.models,
                args.context,
                args.repeats,
                args.cap_usd,
                groups=groups,
                disabled_groups=disabled_groups,
                topologies=design_info["topologies"],
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        elif args.phase == "ws4":
            manifests = run_ws4(
                workspace,
                args.models,
                args.context,
                args.repeats,
                args.cap_usd,
                groups=groups,
                disabled_groups=disabled_groups,
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        elif args.phase == "ablation":
            manifests = run_ablation(
                workspace,
                args.models,
                args.repeats,
                args.cap_usd,
                groups=groups,
                disabled_groups=disabled_groups,
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        elif args.phase == "placebo":
            manifests = run_placebo(
                workspace,
                args.models,
                args.repeats,
                args.cap_usd,
                groups=groups,
                disabled_groups=disabled_groups,
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        else:
            raise ValueError(f"unknown phase: {args.phase}")
    except BudgetExceeded as exc:
        print(f"cost cap reached: {exc}", file=sys.stderr)
        print("Completed runs are kept; lower the cap or rerun the phase.", file=sys.stderr)
    _print_manifests(manifests)
    record_design(workspace, design_info)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    summary = score_all(_workspace(args))
    print(
        f"scored {len(summary.get('runs', []))} runs + "
        f"{len(summary.get('baselines', []))} baselines"
    )
    print(f"summary: {_workspace(args) / 'results' / 'summary.json'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    workspace = _workspace(args)
    if args.report_command not in (None, "html"):
        raise ValueError("use report html")
    summary_path = workspace / "results" / "summary.json"
    summary = read_json(summary_path) if summary_path.is_file() else score_all(workspace)
    target = write_report(workspace, summary)
    print(f"report: {target}")
    if getattr(args, "out", None):
        out = Path(args.out).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"copied: {out}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    groups = getattr(args, "groups", None)
    disabled_groups = getattr(args, "disabled_groups", None)
    design = getattr(args, "design", None)
    if design is None and not getattr(args, "yes", False):
        if sys.stdin.isatty() and sys.stdout.isatty():
            design = prompt_design()
    design = design or "pilot"
    if (
        groups is None
        and disabled_groups is None
        and not getattr(args, "yes", False)
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    ):
        groups = prompt_groups()
    result = run_all(
        _workspace(args),
        accepted=args.yes,
        repeats=args.repeats,
        cap_usd=args.cap_usd,
        model_names=args.models,
        full=args.full,
        groups=groups,
        disabled_groups=disabled_groups,
        fraction=getattr(args, "fraction", 1.0),
        design=design,
        force_main=bool(getattr(args, "force_main", False)),
        timeout=getattr(args, "timeout", None),
    )
    counts: dict[str, int] = {}
    for manifest in result["manifests"]:
        phase = str(manifest.get("phase"))
        counts[phase] = counts.get(phase, 0) + 1
    print(f"design: {result.get('design', {}).get('status', 'not recorded')}")
    print("workstreams:")
    print(f"  WS1 bed      {counts.get('ws1', 0)} run(s)")
    print(f"  WS2 contexts {counts.get('ws2', 0)} run(s)")
    print(f"  WS3 topology {counts.get('ws3', 0) + counts.get('full', 0)} run(s)")
    print(f"  WS4 models   {counts.get('ws4', 0)} run(s)")
    print(f"  ablation/placebo {counts.get('ablation', 0) + counts.get('placebo', 0)} run(s)")
    print(f"best ws2 context: {result['best_context']}")
    _print_manifests(result["manifests"])
    print(f"story: {result.get('story', 'not generated')}")
    print(f"report: {result['report']}")
    return 0


def interactive(workspace: Path) -> int:
    print("oic-bench interactive mode")
    print("1) init workspace")
    print("2) build and test bed")
    print("3) run everything (ws2 -> ws4, score, report)")
    print("4) score")
    print("5) report html")
    print("6) models list")
    print("q) quit")
    while True:
        try:
            choice = input("choice> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if choice in {"q", "quit", "exit"}:
            return 0
        args = argparse.Namespace(workspace=str(workspace))
        if choice == "1":
            args.force = False
            cmd_init(args)
        elif choice == "2":
            args.bed_command = "build"
            cmd_bed(args)
            args.bed_command = "test"
            cmd_bed(args)
        elif choice == "3":
            groups = prompt_groups() if sys.stdin.isatty() else None
            design = prompt_design() if sys.stdin.isatty() else "pilot"
            cmd_all(
                argparse.Namespace(
                    workspace=str(workspace),
                    yes=True,
                    repeats=1,
                    cap_usd=DEFAULT_CAP_USD,
                    models=None,
                    full=False,
                    fraction=1.0,
                    groups=groups,
                    disabled_groups=None,
                    design=design,
                    force_main=False,
                )
            )
        elif choice == "4":
            cmd_score(args)
        elif choice == "5":
            args.report_command = "html"
            args.out = None
            cmd_report(args)
        elif choice == "6":
            args.json = False
            cmd_models_list(args)
        else:
            print("unknown choice")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    workspace = _workspace(args)
    if not args.command:
        if sys.stdin.isatty() and sys.stdout.isatty():
            return interactive(workspace)
        parser.print_help()
        return 0
    try:
        if args.command == "init":
            return cmd_init(args)
        if args.command == "setup":
            return cmd_setup(args)
        if args.command == "models":
            if args.models_command == "list":
                return cmd_models_list(args)
            if args.models_command == "add":
                return cmd_models_add(args)
            raise ValueError("use models list or models add")
        if args.command == "bed":
            return cmd_bed(args)
        if args.command == "prereg":
            return cmd_prereg(args)
        if args.command == "run":
            return cmd_run(args)
        if args.command == "score":
            return cmd_score(args)
        if args.command == "report":
            return cmd_report(args)
        if args.command == "all":
            return cmd_all(args)
        raise ValueError(f"unknown command: {args.command}")
    except (BedError, ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
