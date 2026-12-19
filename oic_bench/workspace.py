"""Workspace scaffolding, bed build and bed self-tests."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any

from .bed import (
    ADVERSARIAL_TYPES,
    answer_key,
    gold_action_coverage,
    load_cases,
    load_policy,
    validate_bed,
)
from .representations import (
    REPRESENTATIONS,
    TOKEN_BUDGET,
    build_all,
    build_representation,
)
from .util import write_json, write_text

ENV_EXAMPLE = """# Copy to .env (gitignored) and fill only the variables you need.
# Never commit real values. The harness reads names, not values.
WATSONX_APIKEY=
WATSONX_PROJECT=
OPENAI_API_KEY=
"""


def package_bed_dir() -> Path:
    return Path(__file__).resolve().parent / "bed_data"


def source_bed_dir() -> Path:
    packaged = package_bed_dir()
    if (packaged / "policy.json").is_file():
        return packaged
    return Path(__file__).resolve().parent.parent / "data"


def workspace_paths(workspace: Path) -> dict[str, Path]:
    return {
        "root": workspace,
        "data": workspace / "data",
        "cases": workspace / "data" / "cases",
        "policy": workspace / "data" / "policy.json",
        "results": workspace / "results",
        "reports": workspace / "reports",
        "prereg": workspace / "prereg",
        "derived": workspace / "data" / "derived",
    }


def init_workspace(
    workspace: Path, force: bool = False, demo: bool = True
) -> dict[str, Path]:
    workspace = workspace.resolve()
    paths = workspace_paths(workspace)
    paths["data"].mkdir(parents=True, exist_ok=True)
    paths["cases"].mkdir(parents=True, exist_ok=True)
    paths["results"].mkdir(parents=True, exist_ok=True)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    paths["prereg"].mkdir(parents=True, exist_ok=True)
    if demo:
        source = source_bed_dir()
        policy_target = paths["policy"]
        if force or not policy_target.is_file():
            shutil.copyfile(source / "policy.json", policy_target)
        for source_case in sorted((source / "cases").glob("*.json")):
            target = paths["cases"] / source_case.name
            if force or not target.is_file():
                shutil.copyfile(source_case, target)
    env_example = workspace / ".env.example"
    if force or not env_example.is_file():
        write_text(env_example, ENV_EXAMPLE)
    models = workspace / "models.json"
    if force or not models.is_file():
        from .backends import default_model_configs, save_model_configs

        save_model_configs(workspace, default_model_configs())
    return paths


def bed_build(workspace: Path) -> dict[str, Any]:
    workspace = workspace.resolve()
    paths = workspace_paths(workspace)
    validation = validate_bed(paths["data"])
    if not validation["ok"]:
        raise ValueError("bed validation failed: " + "; ".join(validation["problems"]))
    from .asof import eligible_records

    cases = load_cases(paths["data"])
    policy = load_policy(paths["data"])
    key = answer_key(cases, policy)
    paths["derived"].mkdir(parents=True, exist_ok=True)
    write_json(paths["derived"] / "answer_key.json", key)
    write_text(
        paths["derived"] / "rules.md",
        "# Policy reference\n\n"
        + f"Version: {policy.get('version')}\n\n"
        + "\n".join(
            f"- **{rule.get('id')}** (priority {rule.get('priority')}): "
            f"{rule.get('description')} Decision: `{rule.get('decision')}`"
            for rule in sorted(
                policy.get("rules", []),
                key=lambda rule: -float(rule.get("priority", 0)),
            )
        )
        + "\n",
    )
    wiki_parts = []
    graph_parts = []
    ingestion: dict[str, Any] = {"cases": {}, "summary": {}}
    times: dict[str, list[float]] = {name: [] for name in REPRESENTATIONS}
    for case in cases:
        visible = eligible_records(case.get("records", []), case.get("decision_at"))
        per_case: dict[str, Any] = {}
        views = {}
        for name in REPRESENTATIONS:
            started = time.perf_counter()
            view = build_representation(name, case, policy, visible)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            views[name] = view
            times[name].append(elapsed_ms)
            per_case[name] = {
                "ms": round(elapsed_ms, 3),
                "bytes": len(view.text),
                "tokens": view.token_estimate,
                "records": len(view.included_record_ids),
                "truncated": view.truncated,
            }
        ingestion["cases"][str(case["id"])] = per_case
        wiki_parts.append(views["C_wiki"].text)
        graph_parts.append(views["D_graph"].text)
    for name in REPRESENTATIONS:
        per = [ingestion["cases"][str(case["id"])][name] for case in cases]
        ingestion["summary"][name] = {
            "mean_ms": round(sum(item["ms"] for item in per) / len(per), 3) if per else 0.0,
            "mean_bytes": round(sum(item["bytes"] for item in per) / len(per), 1) if per else 0.0,
            "mean_tokens": round(sum(item["tokens"] for item in per) / len(per), 1) if per else 0.0,
            "mean_records": round(sum(item["records"] for item in per) / len(per), 1) if per else 0.0,
        }
    write_text(paths["derived"] / "wiki.md", "\n\n---\n\n".join(wiki_parts) + "\n")
    write_text(paths["derived"] / "graph.txt", "\n\n---\n\n".join(graph_parts) + "\n")
    write_json(paths["derived"] / "ingestion.json", ingestion)
    write_json(paths["derived"] / "validation.json", validation)
    return {
        "ok": True,
        "cases": len(cases),
        "adversarial_types": validation["adversarial_types"],
        "key_status": key["status"],
        "agreement_rate": key["agreement_rate"],
        "derived": str(paths["derived"]),
        "ingestion": ingestion["summary"],
    }


def bed_test(workspace: Path) -> dict[str, Any]:
    """Self-tests for the bed rules: as-of, permitted views, token budget."""
    workspace = workspace.resolve()
    paths = workspace_paths(workspace)
    cases = load_cases(paths["data"])
    policy = load_policy(paths["data"])
    checks: list[dict[str, Any]] = []
    problems: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            problems.append(f"{name}: {detail}")

    check("case_count", len(cases) >= 5, f"{len(cases)} cases")
    seen_types = sorted(
        {str(kind) for case in cases for kind in case.get("adversarial", []) or []}
    )
    check(
        "adversarial_coverage",
        ADVERSARIAL_TYPES.issubset(set(seen_types)),
        f"seen {seen_types}",
    )
    coverage = gold_action_coverage(cases, policy)
    check(
        "gold_action_coverage",
        not coverage["problems"],
        "; ".join(coverage["problems"])
        or (
            f"every required action is a gold decision at least "
            f"{coverage['minimum']} time(s): {coverage['counts']}"
        ),
    )

    key = answer_key(cases, policy)
    check("key_provisional", key["status"] == "PROVISIONAL", key["status"])
    check(
        "double_engine_agreement",
        key["agreement_rate"] >= 0.99,
        f"{key['agreement_rate']:.2f}",
    )

    from .asof import eligible_records, parse_timestamp

    for case in cases:
        decision_at = case.get("decision_at")
        visible = eligible_records(case.get("records", []), decision_at)
        visible_ids = {str(record.get("id")) for record in visible}
        views = build_all(case, policy, visible)
        for name, view in views.items():
            check(
                f"budget:{case['id']}:{name}",
                view.token_estimate <= TOKEN_BUDGET,
                f"{view.token_estimate}/{TOKEN_BUDGET}",
            )
            check(
                f"view_ids:{case['id']}:{name}",
                set(view.included_record_ids) <= visible_ids,
                "view includes only as-of eligible records",
            )
            for record in case.get("records", []):
                acquired = parse_timestamp(record.get("acquired_at"))
                decision = parse_timestamp(decision_at)
                if acquired is None or decision is None or acquired <= decision:
                    continue
                record_id = str(record.get("id"))
                check(
                    f"asof_hidden:{case['id']}:{name}:{record_id}",
                    record_id not in visible_ids
                    and record_id not in view.included_record_ids,
                    "future record is invisible",
                )
        # Same budget means all four views stay within the same declared ceiling.
        check(
            f"same_budget:{case['id']}",
            all(view.token_estimate <= TOKEN_BUDGET for view in views.values()),
            f"all <= {TOKEN_BUDGET}",
        )
        check(
            f"all_representations:{case['id']}",
            set(views) == set(REPRESENTATIONS),
            "A_raw B_curated C_wiki D_graph",
        )

    return {
        "ok": not problems,
        "problems": problems,
        "checks": checks,
        "passed": sum(1 for check in checks if check["ok"]),
        "total": len(checks),
    }
