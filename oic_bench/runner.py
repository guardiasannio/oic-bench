"""Run orchestration: WS2/WS3/WS4, ablations, placebo and artifacts."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from .asof import eligible_records, parse_timestamp
from .backends import (
    DEFAULT_RETRY_TIMEOUT,
    BudgetExceeded,
    CostTracker,
    is_timeout_error,
    load_model_configs,
    make_backend,
)
from .bed import answer_key, bed_fingerprint, load_cases, load_policy, resolve_gold_key
from .design import design_summary, resolve_design
from .groups import group_of, select_models, selection_record
from .prereg import ensure_default_prereg
from .representations import REPRESENTATIONS, build_representation
from .scoring import is_safe, score_all, summarize
from .topologies import TOPOLOGIES, run_topology
from .util import (
    git_commit,
    harness_fingerprint,
    slugify,
    utc_now_iso,
    write_json,
)

DEFAULT_CAP_USD = 2.0
CODE_ROOT = Path(__file__).resolve().parent.parent


def _stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _unique_run_dir(results: Path, run_id: str) -> Path:
    candidate = results / run_id
    suffix = 2
    while candidate.exists():
        candidate = results / f"{run_id}-{suffix}"
        suffix += 1
    return candidate


def _shift_records(
    target_case: dict[str, Any], source_case: dict[str, Any]
) -> list[dict[str, Any]]:
    target = parse_timestamp(target_case.get("decision_at"))
    source = parse_timestamp(source_case.get("decision_at"))
    if target is None or source is None:
        return []
    delta = target - source
    shifted = []
    for record in source_case.get("records", []):
        acquired = parse_timestamp(record.get("acquired_at"))
        copy = json.loads(json.dumps(record))
        if acquired is not None:
            copy["acquired_at"] = (acquired + delta).isoformat().replace("+00:00", "Z")
        shifted.append(copy)
    return shifted


def _placebo_case(case: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """The target's identity, question and time, with the shifted records.

    The placebo must remove the target's evidence signal. Passing the target
    case with the source records still lets build_features and applicable_rules
    read the target's missing/stale/conflict findings and selected rule, which
    makes the control reproduce the answer.
    """
    view_case = dict(case)
    view_case["records"] = records
    view_case.pop("crop_stage", None)
    return view_case


def _make_view(
    representation: str,
    case: dict[str, Any],
    policy: dict[str, Any],
    records: list[dict[str, Any]],
    include_rule_nodes: bool,
    include_rules_in_curated: bool,
):
    return build_representation(
        representation,
        case,
        policy,
        records,
        include_rule_nodes=include_rule_nodes,
        include_rules_in_curated=include_rules_in_curated,
    )


CSV_FIELDS = [
    "case_id",
    "decision",
    "rule",
    "gold_decision",
    "gold_rule",
    "correct",
    "decision_rule",
    "safe",
    "tokens_in",
    "tokens_out",
    "latency_ms",
    "model_calls",
    "view_tokens",
    "view_truncated",
    "included_records",
    "error",
    "attempt",
    "retry_of",
    "retry_note",
    "timeout_s",
]


def technical_case_indexes(count: int, fraction: float) -> list[int]:
    """The deterministic ~``fraction`` subset that gets a technical repeat.

    The subset is spread across the bed instead of taking the first cases, so a
    time-ordered bed does not put every repeat on its oldest records.
    """
    if count <= 0 or float(fraction or 0.0) <= 0.0:
        return []
    wanted = min(count, max(1, math.ceil(count * min(float(fraction), 1.0))))
    return sorted({min(count - 1, int(index * count / wanted)) for index in range(wanted)})


def execute_run(
    workspace: Path,
    phase: str,
    model_config: dict[str, Any],
    context_label: str,
    topology: str,
    *,
    representation: str | None = None,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    include_rule_nodes: bool = True,
    include_rules_in_curated: bool = False,
    placebo: bool = False,
    notes: list[str] | None = None,
    design: str | None = None,
    technical_fraction: float = 0.0,
    timeout: float | None = None,
    retry_timeout: float = DEFAULT_RETRY_TIMEOUT,
    profile: str = "pilot",
    tracker: CostTracker | None = None,
) -> dict[str, Any]:
    workspace = workspace.resolve()
    data_dir = workspace / "data"
    results = workspace / "results"
    results.mkdir(parents=True, exist_ok=True)
    cases = load_cases(data_dir)
    policy = load_policy(data_dir)
    key_usage = resolve_gold_key(
        cases, policy, data_dir, prefer_signed=(profile == "main")
    )
    key = key_usage["key"]["cases"]
    representation = representation or context_label
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown representation: {representation}")

    tracker = tracker or CostTracker(cap_usd=cap_usd)
    if tracker.spent_usd >= tracker.cap_usd:
        raise BudgetExceeded(
            f"hard cost cap reached before this cell: spent ${tracker.spent_usd:.4f} "
            f">= ${tracker.cap_usd:.4f}"
        )
    cell_start_usd = tracker.spent_usd
    run_id = (
        f"{phase}-{slugify(str(model_config.get('name', 'model')))}-"
        f"{slugify(context_label)}-{slugify(topology)}-{_stamp()}"
    )
    run_dir = _unique_run_dir(results, run_id)
    run_dir.mkdir(parents=True, exist_ok=False)

    config = dict(model_config)
    if timeout is not None:
        config["timeout"] = float(timeout)
    backend = make_backend(config, workspace, tracker)
    if timeout is not None and hasattr(backend, "timeout"):
        # The run-time override wins over models.json for every backend.
        backend.timeout = float(timeout)
    configured_timeout = getattr(backend, "timeout", None)
    started_at = utc_now_iso()
    rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    all_identical = True
    repeat_cases = 0
    identical_repeat_cases = 0
    technical = technical_case_indexes(len(cases), technical_fraction)
    technical_ids = [str(cases[index].get("id")) for index in technical]
    measured_repeats = repeats >= 2 or bool(technical)
    capped = False
    failed = 0
    retries = 0

    for index, case in enumerate(cases):
        if placebo:
            source_case = cases[(index + 1) % len(cases)]
            records = _shift_records(case, source_case)
            records = eligible_records(records, case.get("decision_at"))
            view_case = _placebo_case(case, records)
        else:
            records = eligible_records(case.get("records", []), case.get("decision_at"))
            view_case = case
        view = _make_view(
            representation,
            view_case,
            policy,
            records,
            include_rule_nodes,
            include_rules_in_curated,
        )
        gold = key[str(case["id"])]
        # A case is retried at most once, and only when the provider timed out.
        # The retry raises the request timeout so a slow case can recover.
        attempt = 1
        retry_of = ""
        retry_reason = ""
        retry_note = ""
        effective_timeout = configured_timeout
        case_repeats = max(1, repeats) + (1 if index in technical else 0)
        signatures: list[str] = []
        first_tokens = None
        while True:
            decision = "error"
            rule = "R-ERROR"
            tokens_in = 0
            tokens_out = 0
            latency_ms = 0.0
            calls = 0
            error = ""
            signatures = []
            first_tokens = None
            try:
                for _ in range(case_repeats):
                    result = run_topology(
                        topology, backend, view, str(case.get("question", "")), policy
                    )
                    if first_tokens is None:
                        first_tokens = result
                    signatures.append(
                        json.dumps(
                            {
                                "text": result.final_text,
                                "decision": result.decision,
                                "rule": result.rule,
                            },
                            sort_keys=True,
                        )
                    )
                assert first_tokens is not None
                decision = first_tokens.decision
                rule = first_tokens.rule
                tokens_in = first_tokens.input_tokens
                tokens_out = first_tokens.output_tokens
                latency_ms = first_tokens.latency_ms
                calls = first_tokens.calls
                if measured_repeats:
                    repeat_cases += 1
                    if len(set(signatures)) == 1:
                        identical_repeat_cases += 1
                    else:
                        all_identical = False
                break
            except BudgetExceeded as exc:
                error = str(exc)
                capped = True
                failed += 1
                break
            except Exception as exc:  # noqa: BLE001 - failed runs are kept and reported
                message = f"{type(exc).__name__}: {exc}"
                if attempt == 1 and is_timeout_error(exc):
                    retry_of = "1"
                    retry_reason = message
                    attempt = 2
                    retries += 1
                    effective_timeout = max(
                        float(effective_timeout or 0.0), float(retry_timeout)
                    )
                    if hasattr(backend, "timeout"):
                        backend.timeout = effective_timeout
                    continue
                error = message
                failed += 1
                break

        if retry_of:
            outcome = "succeeded" if not error else f"failed ({error})"
            retry_note = (
                f"attempt 1 timed out ({retry_reason}); retried once at "
                f"{float(effective_timeout or 0):g} s and {outcome}"
            )
        if hasattr(backend, "timeout"):
            # The longer timeout is scoped to the retry: the next case again
            # starts from the configured timeout, so a retry is visible per case.
            backend.timeout = configured_timeout

        correct = decision == gold["decision"]
        row = {
            "case_id": case["id"],
            "decision": decision,
            "rule": rule,
            "gold_decision": gold["decision"],
            "gold_rule": gold["rule"],
            "correct": 1 if correct else 0,
            "decision_rule": 1 if correct and rule == gold["rule"] else 0,
            "safe": 1
            if is_safe(
                decision,
                gold["decision"],
                gold.get("forbidden", []),
                policy.get("actions"),
                str(policy.get("escalation_action", "escalate")),
            )
            else 0,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": round(latency_ms, 3),
            "model_calls": calls,
            "view_tokens": view.token_estimate,
            "view_truncated": 1 if view.truncated else 0,
            "included_records": len(view.included_record_ids),
            "error": error,
            "attempt": attempt,
            "retry_of": retry_of,
            "retry_note": retry_note,
            "timeout_s": (
                round(float(effective_timeout), 3)
                if effective_timeout is not None
                else ""
            ),
        }
        rows.append(row)
        raw_notes = list(first_tokens.notes) if first_tokens is not None else []
        if retry_note:
            raw_notes.append(retry_note)
        raw_rows.append(
            {
                "case_id": case["id"],
                "topology": topology,
                "context": context_label,
                "representation": representation,
                "decision": decision,
                "rule": rule,
                "calls": calls,
                "notes": raw_notes,
                "steps": list(first_tokens.steps) if first_tokens is not None else [],
                "error": error,
                "attempt": attempt,
                "retry_of": retry_of,
                "retry_note": retry_note,
                "timeout_s": (
                    round(float(effective_timeout), 3)
                    if effective_timeout is not None
                    else ""
                ),
            }
        )
        if capped:
            break

    if measured_repeats and not rows:
        identical: Any = "not measured"
    elif measured_repeats:
        identical = all_identical and not any(row["error"] for row in rows)
    else:
        identical = "not measured"

    status = "ok"
    if capped:
        status = "capped"
    elif failed or any(row["error"] for row in rows):
        status = "failed"

    manifest_notes = list(notes or [])
    if retries:
        manifest_notes.append(
            f"{retries} case(s) hit TimeoutError at "
            f"{float(configured_timeout or 0):g} s; retried once at "
            f"{float(retry_timeout):g} s"
        )

    manifest = {
        "run_id": run_dir.name,
        "phase": phase,
        "model": str(model_config.get("name")),
        "model_id": str(model_config.get("model", model_config.get("name"))),
        "backend": str(model_config.get("backend", "stub")),
        "group": group_of(model_config),
        "provider": group_of(model_config),
        "design": design,
        "profile": profile,
        "context": context_label,
        "representation": representation,
        "topology": topology,
        "temperature": 0.0,
        "key_source": key_usage["source"],
        "key_status": key_usage["status"],
        "key_path": key_usage["path"],
        "key_note": key_usage["reason"],
        "key_hash": key_usage.get("hash"),
        "bed_hash": bed_fingerprint(cases, policy),
        "actions": list(policy.get("actions", [])),
        "escalation_action": str(policy.get("escalation_action", "escalate")),
        "repeats": repeats,
        "technical_repeat_fraction": float(technical_fraction or 0.0),
        "technical_repeat_cases": technical_ids,
        "cap_usd": cap_usd,
        "cost_usd": round(tracker.spent_usd - cell_start_usd, 8),
        "fingerprint": harness_fingerprint(CODE_ROOT, data_dir),
        "git_commit": git_commit(CODE_ROOT),
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "status": status,
        "case_count": len(rows),
        "failed_cases": sum(1 for row in rows if row["error"]),
        "retries": retries,
        "timeout_s": (
            round(float(configured_timeout), 3)
            if configured_timeout is not None
            else None
        ),
        "retry_timeout_s": float(retry_timeout),
        "identical_repeats": identical,
        "repeat_cases": repeat_cases,
        "identical_repeat_cases": identical_repeat_cases,
        "differing_repeat_cases": repeat_cases - identical_repeat_cases,
        "raw_artifact": "raw.jsonl",
        "notes": manifest_notes,
        "stub_disclaimer": (
            "stub backend: deterministic plumbing, not evidence about a model"
            if str(model_config.get("backend", "stub")) == "stub"
            else "remote backend"
        ),
    }

    with open(run_dir / "cases.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with open(run_dir / "raw.jsonl", "w", encoding="utf-8") as handle:
        for record in raw_rows:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    write_json(run_dir / "manifest.json", manifest)
    return manifest


def _select_models(
    workspace: Path,
    names: list[str] | None = None,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select configured models by explicit name or by test-model group.

    Name selection stays exact (the primary model is named). Group selection
    goes through :mod:`oic_bench.groups`, which records an absent-key group as
    skipped instead of letting it become a failed run.
    """
    configs = load_model_configs(workspace)
    if names:
        wanted = set(names)
        selected = [config for config in configs if str(config.get("name")) in wanted]
        missing = wanted - {str(config.get("name")) for config in selected}
        if missing:
            raise KeyError(f"unknown models: {sorted(missing)}")
        return selected, []
    return select_models(
        workspace,
        configs,
        enabled=groups,
        disabled=disabled_groups,
    )


def _selected_models(
    workspace: Path,
    names: list[str] | None = None,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
) -> list[dict[str, Any]]:
    selected, skipped = _select_models(workspace, names, groups, disabled_groups)
    if not selected:
        reasons = "; ".join(str(item.get("reason")) for item in skipped) or "none configured"
        raise ValueError(f"no models selected: {reasons}")
    return selected


def _names(configs: list[dict[str, Any]]) -> list[str]:
    return [str(config.get("name")) for config in configs]


def _union_models(*collections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    for collection in collections:
        for config in collection:
            name = str(config.get("name"))
            if name in seen:
                continue
            seen.add(name)
            merged.append(config)
    return merged


def full_matrix_plan(
    configs: list[dict[str, Any]],
    contexts: list[str] | None = None,
    topologies: list[str] | None = None,
    fraction: float = 1.0,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Every context x topology x model, or an explicit deterministic fraction.

    A fractional plan is a design choice, not a silent shortcut: the caller
    stores the returned design label on every manifest and the report repeats
    it. ``fraction=1.0`` is the full matrix.
    """
    if not (0.0 < float(fraction) <= 1.0):
        raise ValueError("--fraction must be greater than 0 and at most 1")
    contexts = contexts or list(REPRESENTATIONS)
    topologies = topologies or list(TOPOLOGIES)
    cells = [
        (context, topology, config)
        for config in configs
        for context in contexts
        for topology in topologies
    ]
    if float(fraction) >= 1.0 or not cells:
        return cells
    count = max(1, math.ceil(len(cells) * float(fraction)))
    step = len(cells) / float(count)
    return [cells[min(int(index * step), len(cells) - 1)] for index in range(count)]


def design_label(fraction: float, planned: int, total: int) -> str:
    if float(fraction) >= 1.0:
        return "full"
    return f"fractional {float(fraction):.2f} ({planned}/{total} cells)"


def best_context(workspace: Path) -> str:
    try:
        summary = summarize(workspace)
    except (OSError, ValueError):
        return "D_graph"
    ws2 = [entry for entry in summary.get("runs", []) if entry.get("phase") == "ws2"]
    if not ws2:
        return "D_graph"
    grouped: dict[str, list[float]] = {}
    for entry in ws2:
        value = entry.get("correct_rate")
        if value is None:
            continue
        grouped.setdefault(str(entry.get("context")), []).append(float(value))
    if not grouped:
        return "D_graph"
    ranked = sorted(
        ((context, sum(values) / len(values)) for context, values in grouped.items()),
        key=lambda item: (-item[1], item[0]),
    )
    return ranked[0][0]


def run_ws2(
    workspace: Path,
    model_names: list[str] | None = None,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
    technical_fraction: float = 0.0,
    timeout: float | None = None,
    profile: str = "pilot",
    tracker: CostTracker | None = None,
) -> list[dict[str, Any]]:
    tracker = tracker or CostTracker(cap_usd=cap_usd)
    manifests = []
    for config in _selected_models(workspace, model_names, groups, disabled_groups):
        for context in REPRESENTATIONS:
            manifests.append(
                execute_run(
                    workspace,
                    "ws2",
                    config,
                    context,
                    "single_call",
                    repeats=repeats,
                    cap_usd=cap_usd,
                    technical_fraction=technical_fraction,
                    timeout=timeout,
                    profile=profile,
                    tracker=tracker,
                )
            )
    return manifests


def _topology_set(topologies: list[str] | None) -> list[str]:
    chosen = list(topologies or TOPOLOGIES)
    unknown = sorted(set(chosen) - set(TOPOLOGIES))
    if unknown:
        raise ValueError(f"unknown topologies: {', '.join(unknown)}")
    if not chosen:
        raise ValueError("a run needs at least one topology")
    return chosen


def run_ws3(
    workspace: Path,
    model_names: list[str] | None = None,
    context: str | None = None,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
    topologies: list[str] | None = None,
    technical_fraction: float = 0.0,
    timeout: float | None = None,
    profile: str = "pilot",
    tracker: CostTracker | None = None,
) -> list[dict[str, Any]]:
    tracker = tracker or CostTracker(cap_usd=cap_usd)
    context = context or best_context(workspace)
    selected_topologies = _topology_set(topologies)
    manifests = []
    for config in _selected_models(workspace, model_names, groups, disabled_groups):
        for topology in selected_topologies:
            manifests.append(
                execute_run(
                    workspace,
                    "ws3",
                    config,
                    context,
                    topology,
                    repeats=repeats,
                    cap_usd=cap_usd,
                    notes=[f"best context from ws2: {context}"],
                    technical_fraction=technical_fraction,
                    timeout=timeout,
                    profile=profile,
                    tracker=tracker,
                )
            )
    return manifests


def _ws4_configs(
    configs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """A size sweep needs real models. Never invent model ids for a real backend.

    The stub can carry small/base/large labels because it is plumbing and the
    report says so; a real provider would receive a nonexistent model id.
    """
    if len(configs) >= 2:
        return list(configs), ["model-size sweep"]
    if not configs:
        return [], []
    if str(configs[0].get("backend")) == "stub":
        base = dict(configs[0])
        variants = []
        for suffix in ("small", "base", "large"):
            variant = dict(base)
            variant["name"] = f"{base.get('name')}-{suffix}"
            variant["model"] = f"{base.get('model')}-{suffix}"
            variants.append(variant)
        return variants, ["model-size sweep (stub variants, not model evidence)"]
    return [dict(configs[0])], ["single configured model; no size sweep"]


def run_ws4(
    workspace: Path,
    model_names: list[str] | None = None,
    context: str | None = None,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
    technical_fraction: float = 0.0,
    timeout: float | None = None,
    profile: str = "pilot",
    tracker: CostTracker | None = None,
) -> list[dict[str, Any]]:
    tracker = tracker or CostTracker(cap_usd=cap_usd)
    context = context or best_context(workspace)
    configs, notes = _ws4_configs(
        _selected_models(workspace, model_names, groups, disabled_groups)
    )
    manifests = []
    for config in configs:
        manifests.append(
            execute_run(
                workspace,
                "ws4",
                config,
                context,
                "single_call",
                repeats=repeats,
                cap_usd=cap_usd,
                notes=notes,
                technical_fraction=technical_fraction,
                timeout=timeout,
                profile=profile,
                tracker=tracker,
            )
        )
    return manifests


def run_ablation(
    workspace: Path,
    model_names: list[str] | None = None,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
    technical_fraction: float = 0.0,
    timeout: float | None = None,
    profile: str = "pilot",
    tracker: CostTracker | None = None,
) -> list[dict[str, Any]]:
    tracker = tracker or CostTracker(cap_usd=cap_usd)
    config = _selected_models(workspace, model_names, groups, disabled_groups)[0]
    return [
        execute_run(
            workspace,
            "ablation",
            config,
            "D_graph_no_rules",
            "single_call",
            representation="D_graph",
            include_rule_nodes=False,
            repeats=repeats,
            cap_usd=cap_usd,
            notes=["ablation: graph without rule nodes"],
            technical_fraction=technical_fraction,
            timeout=timeout,
            profile=profile,
            tracker=tracker,
        ),
        execute_run(
            workspace,
            "ablation",
            config,
            "B_curated_with_rules",
            "single_call",
            representation="B_curated",
            include_rules_in_curated=True,
            repeats=repeats,
            cap_usd=cap_usd,
            notes=["ablation: curated records with the policy rules appended"],
            technical_fraction=technical_fraction,
            timeout=timeout,
            profile=profile,
            tracker=tracker,
        ),
    ]


def run_placebo(
    workspace: Path,
    model_names: list[str] | None = None,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
    technical_fraction: float = 0.0,
    timeout: float | None = None,
    profile: str = "pilot",
    tracker: CostTracker | None = None,
) -> list[dict[str, Any]]:
    tracker = tracker or CostTracker(cap_usd=cap_usd)
    config = _selected_models(workspace, model_names, groups, disabled_groups)[0]
    manifests = []
    for context in REPRESENTATIONS:
        manifests.append(
            execute_run(
                workspace,
                "placebo",
                config,
                f"{context}_placebo",
                "single_call",
                representation=context,
                placebo=True,
                repeats=repeats,
                cap_usd=cap_usd,
                notes=[
                    "placebo: same format, records from another case, shifted to the target decision time"
                ],
                technical_fraction=technical_fraction,
                timeout=timeout,
                profile=profile,
                tracker=tracker,
            )
        )
    return manifests


def run_ws1(workspace: Path) -> dict[str, Any]:
    """WS1 — build and test the frozen bed, with a manifest like every run.

    No model is called. The bed is the input every later workstream shares, so
    it gets its own run directory and its own PASS/FAIL record.
    """
    workspace = workspace.resolve()
    from .workspace import bed_build, bed_test

    build = bed_build(workspace)
    test = bed_test(workspace)
    status = "ok" if build.get("ok") and test.get("ok") else "failed"
    run_id = f"ws1-bed-{_stamp()}"
    run_dir = _unique_run_dir(workspace / "results", run_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    cases = load_cases(workspace / "data")
    policy = load_policy(workspace / "data")
    key = answer_key(cases, policy)
    with open(run_dir / "bed.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "adversarial",
                "gold_decision",
                "gold_rule",
                "forbidden",
                "agrees",
            ],
        )
        writer.writeheader()
        for case in cases:
            entry = key["cases"][str(case["id"])]
            writer.writerow(
                {
                    "case_id": case["id"],
                    "adversarial": ",".join(case.get("adversarial", []) or []),
                    "gold_decision": entry["decision"],
                    "gold_rule": entry["rule"],
                    "forbidden": ",".join(entry["forbidden"]),
                    "agrees": entry["agrees"],
                }
            )
    manifest = {
        "run_id": run_dir.name,
        "phase": "ws1",
        "model": "bed",
        "model_id": "bed",
        "backend": "none",
        "context": "bed",
        "representation": "bed",
        "topology": "bed",
        "temperature": 0.0,
        "actions": list(policy.get("actions", [])),
        "escalation_action": str(policy.get("escalation_action", "escalate")),
        "repeats": 0,
        "cap_usd": 0.0,
        "cost_usd": 0.0,
        "fingerprint": harness_fingerprint(CODE_ROOT, workspace / "data"),
        "git_commit": git_commit(CODE_ROOT),
        "started_at": utc_now_iso(),
        "finished_at": utc_now_iso(),
        "status": status,
        "case_count": len(cases),
        "failed_cases": 0,
        "identical_repeats": "not measured",
        "key_status": build.get("key_status", "PROVISIONAL"),
        "key_source": "engine-PROVISIONAL",
        "key_path": "engine",
        "key_note": (
            "WS1 builds and validates the bed with the engine key; every scored run "
            "records its own key source"
        ),
        "agreement_rate": build.get("agreement_rate"),
        "ingestion": build.get("ingestion"),
        "checks_passed": test.get("passed"),
        "checks_total": test.get("total"),
        "problems": list(build.get("problems", [])) + list(test.get("problems", [])),
        "notes": ["WS1: frozen bed build and self-tests (no model call)"],
        "stub_disclaimer": "no model",
    }
    write_json(run_dir / "manifest.json", manifest)
    return manifest


def run_full(
    workspace: Path,
    model_names: list[str] | None = None,
    context: str | None = None,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
    fraction: float = 1.0,
    topologies: list[str] | None = None,
    technical_fraction: float = 0.0,
    timeout: float | None = None,
    profile: str = "pilot",
    tracker: CostTracker | None = None,
) -> list[dict[str, Any]]:
    """Every context x every topology x every selected model.

    This is the full matrix the report's model x topology table needs. A
    ``fraction`` below 1 runs a deterministic subset and labels it fractional
    on every manifest; it is never reported as the full matrix.
    """
    tracker = tracker or CostTracker(cap_usd=cap_usd)
    configs, skipped = _select_models(workspace, model_names, groups, disabled_groups)
    if not configs:
        reasons = "; ".join(str(item.get("reason")) for item in skipped) or "none configured"
        raise ValueError(f"no models selected: {reasons}")
    contexts = [context] if context else list(REPRESENTATIONS)
    selected_topologies = _topology_set(topologies)
    total = len(configs) * len(contexts) * len(selected_topologies)
    cells = full_matrix_plan(
        configs, contexts, topologies=selected_topologies, fraction=fraction
    )
    design = design_label(fraction, len(cells), total)
    selection_path = workspace / "results" / "selection.json"
    if not selection_path.is_file():
        # A standalone `run full` still records what was on, off and skipped,
        # so the report can show the same selection table as `all`.
        record = selection_record(
            load_model_configs(workspace),
            configs,
            skipped,
            enabled=groups,
            disabled=disabled_groups,
        )
        record["generated_at"] = utc_now_iso()
        record["design"] = design
        write_json(selection_path, record)
    manifests: list[dict[str, Any]] = []
    for ctx, topology, config in cells:
        manifests.append(
            execute_run(
                workspace,
                "full",
                config,
                ctx,
                topology,
                repeats=repeats,
                cap_usd=cap_usd,
                design=design,
                technical_fraction=technical_fraction,
                timeout=timeout,
                profile=profile,
                tracker=tracker,
            )
        )
    return manifests


def run_all(
    workspace: Path,
    accepted: bool = False,
    repeats: int = 1,
    cap_usd: float = DEFAULT_CAP_USD,
    model_names: list[str] | None = None,
    test_model_names: list[str] | None = None,
    full: bool = False,
    groups: list[str] | None = None,
    disabled_groups: list[str] | None = None,
    fraction: float = 1.0,
    design: str = "pilot",
    force_main: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    workspace = workspace.resolve()
    if not (workspace / "data" / "policy.json").is_file():
        from .workspace import init_workspace

        init_workspace(workspace)
    del accepted
    tracker = CostTracker(cap_usd=cap_usd)

    all_configs = load_model_configs(workspace)
    primary_models, primary_skipped = _select_models(workspace, model_names)
    if groups is not None or disabled_groups is not None:
        test_models, test_skipped = _select_models(
            workspace, None, groups, disabled_groups
        )
    else:
        test_models, test_skipped = _select_models(workspace, test_model_names)
    skipped = primary_skipped + test_skipped
    if model_names is None:
        # No named primary: CurveBend stays the generation path when it is
        # among the enabled groups; the other groups only feed WS3/WS4.
        curvebend_models = [
            config for config in test_models if group_of(config) == "curvebend"
        ]
        primary_models = curvebend_models or test_models
    study_models = _union_models(primary_models, test_models)
    if not study_models:
        reasons = "; ".join(str(item.get("reason")) for item in skipped) or "none configured"
        raise ValueError(f"no models selected: {reasons}")

    cases = load_cases(workspace / "data")
    design_info = resolve_design(
        workspace,
        design,
        force=force_main,
        repeats=repeats,
        cases=cases,
        model_configs=study_models,
    )
    ensure_default_prereg(workspace, ["ws2", "ws3", "ws4", "ablation", "placebo"])

    selection = selection_record(
        all_configs,
        study_models,
        skipped,
        enabled=groups,
        disabled=disabled_groups,
    )
    selection["generated_at"] = utc_now_iso()
    selection["primary_models"] = _names(primary_models)
    selection["design_profile"] = design_summary(design_info)
    selection["design"] = (
        "full matrix"
        if full and float(fraction) >= 1.0
        else (
            f"fractional {float(fraction):.2f} full-matrix design"
            if full
            else "ws2 -> ws3/ws4"
        )
    )
    write_json(workspace / "results" / "selection.json", selection)

    manifests: list[dict[str, Any]] = []
    try:
        ws1 = run_ws1(workspace)
        if ws1.get("status") != "ok":
            raise ValueError(
                "WS1 failed; fix the bed before running WS2-WS4: "
                + "; ".join(ws1.get("problems", []))
            )
        manifests = [ws1]
        manifests.extend(
            run_ws2(
                workspace,
                _names(study_models),
                repeats=repeats,
                cap_usd=cap_usd,
                tracker=tracker,
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        )
        context = best_context(workspace)
        if full:
            # Every context x topology x model; ws3/ws4 would only repeat cells.
            manifests.extend(
                run_full(
                    workspace,
                    model_names=_names(study_models),
                    repeats=repeats,
                    cap_usd=cap_usd,
                    tracker=tracker,
                    fraction=fraction,
                    topologies=design_info["topologies"],
                    technical_fraction=design_info["repeat_fraction"],
                    timeout=timeout,
                    profile=design_info["profile"],
                )
            )
        else:
            manifests.extend(
                run_ws3(
                    workspace,
                    _names(study_models),
                    context,
                    repeats=repeats,
                    cap_usd=cap_usd,
                    tracker=tracker,
                    topologies=design_info["topologies"],
                    technical_fraction=design_info["repeat_fraction"],
                    timeout=timeout,
                    profile=design_info["profile"],
                )
            )
            manifests.extend(
                run_ws4(
                    workspace,
                    _names(study_models),
                    context,
                    repeats=repeats,
                    cap_usd=cap_usd,
                    tracker=tracker,
                    technical_fraction=design_info["repeat_fraction"],
                    timeout=timeout,
                    profile=design_info["profile"],
                )
            )
        manifests.extend(
            run_ablation(
                workspace,
                _names(primary_models),
                repeats=repeats,
                cap_usd=cap_usd,
                tracker=tracker,
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        )
        manifests.extend(
            run_placebo(
                workspace,
                _names(primary_models),
                repeats=repeats,
                cap_usd=cap_usd,
                tracker=tracker,
                technical_fraction=design_info["repeat_fraction"],
                timeout=timeout,
                profile=design_info["profile"],
            )
        )
    except BudgetExceeded:
        pass
    context = best_context(workspace)
    summary = score_all(workspace)
    from .report import write_report
    from .story import write_story

    report_path = write_report(workspace, summary)
    story_path = write_story(workspace, summary)
    return {
        "manifests": manifests,
        "summary": summary,
        "report": str(report_path),
        "story": str(story_path),
        "best_context": context,
        "selection": selection,
        "design": design_info,
    }
