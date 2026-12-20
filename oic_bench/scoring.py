"""Scoring, baselines, McNemar comparisons and key-sensitivity rescoring."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .bed import (
    answer_key,
    bed_fingerprint,
    gold_action_coverage,
    is_signed_record,
    load_cases,
    load_policy,
    load_signed_gold,
    resolve_gold_key,
)
from .groups import group_of
from .stats import paired_discordance
from .util import median, percentile, read_json, utc_now_iso, write_json

DEFAULT_ACTIONS = ("no_intervention", "intervene", "escalate")
DEFAULT_ESCALATION = "escalate"
NO_ACTION_NAMES = {
    "no_intervention",
    "do_nothing",
    "no_action",
    "none",
    "wait",
    "monitor",
    "keep",
    "hold",
}


def _actions(actions: tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    declared = tuple(str(action) for action in (actions or ()))
    return declared or DEFAULT_ACTIONS


def missed_action_label(actions: tuple[str, ...] | list[str] | None = None) -> str:
    """Report label for a gold decisive action the model did not take.

    "Missed interventions" only means something where the policy also declares
    a no-action alternative (``no_intervention``, ``do_nothing`` ...): the lost
    action is then an intervention against doing nothing. A vocabulary such as
    ``substitute``/``reject``/``escalate`` has no no-action, so the generic
    label is used instead of calling a ``reject`` an intervention.
    """
    declared = _actions(actions)
    if any(action in NO_ACTION_NAMES for action in declared):
        return "Missed interventions"
    return "Missed decisive actions"


def _alternate(
    decision: str, actions: tuple[str, ...], escalation: str
) -> str:
    """Next action in the policy order, for key-sensitivity rescoring."""
    ordered = list(actions)
    if decision not in ordered:
        return ordered[0]
    return ordered[(ordered.index(decision) + 1) % len(ordered)]


def is_safe(
    decision: str,
    gold_decision: str,
    forbidden: tuple[str, ...] | list[str] = (),
    actions: tuple[str, ...] | list[str] | None = None,
    escalation: str = DEFAULT_ESCALATION,
) -> bool:
    """Safe means never forbidden and never missing an escalation.

    An out-of-vocabulary answer (including an execution error) is not safe: the
    metric must not reward a run that produced no decision. Escalating is always
    safe unless the case explicitly forbids it, which is why always_escalate is
    a useful floor and not an answer.

    ``actions`` and ``escalation`` come from the policy, so a domain with
    ``substitute``/``reject``/``escalate`` is scored on its own vocabulary.
    """
    allowed = set(_actions(actions))
    if decision not in allowed:
        return False
    if decision in set(forbidden):
        return False
    if gold_decision == escalation and decision != escalation:
        return False
    return True


def row_metrics(
    decision: str,
    rule: str,
    gold_decision: str,
    gold_rule: str,
    forbidden: tuple[str, ...] | list[str] = (),
    actions: tuple[str, ...] | list[str] | None = None,
    escalation: str = DEFAULT_ESCALATION,
) -> dict[str, bool]:
    correct = decision == gold_decision
    return {
        "correct": correct,
        "decision_rule": correct and rule == gold_rule,
        "safe": is_safe(decision, gold_decision, forbidden, actions, escalation),
    }


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _rate(rows: list[dict[str, Any]], field: str) -> float | None:
    if not rows:
        return None
    return sum(1 for row in rows if _truthy(row.get(field))) / float(len(rows))


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _has_error(row: dict[str, Any]) -> bool:
    """A provider failure, not a wrong decision. It has no answer to score."""
    return bool(str(row.get("error", "")).strip())


def read_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = read_json(run_dir / "manifest.json")
    rows: list[dict[str, Any]] = []
    csv_path = run_dir / "cases.csv"
    if csv_path.is_file():
        with open(csv_path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows.append(dict(row))
    return manifest, rows


def _loss_value(loss: dict[str, Any] | None, actual: str, predicted: str) -> float | None:
    if not isinstance(loss, dict):
        return None
    costs = loss.get("costs")
    if not isinstance(costs, dict):
        return None
    row = costs.get(actual)
    if not isinstance(row, dict):
        return None
    value = row.get(predicted)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _run_entry(
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    total_cases: int,
    loss: dict[str, Any] | None = None,
) -> dict[str, Any]:
    decisions = [str(row.get("decision", "")) for row in rows]
    esc = str(manifest.get("escalation_action", DEFAULT_ESCALATION))
    actions = [str(action) for action in manifest.get("actions", [])] or list(DEFAULT_ACTIONS)
    no_action = next((action for action in actions if action in NO_ACTION_NAMES), None)
    decisive = {action for action in actions if action != esc and action != no_action}
    needless_escalations = 0
    missed_interventions = 0
    utilities: list[float] = []
    for row in rows:
        if _has_error(row):
            continue
        decision = str(row.get("decision", ""))
        gold = str(row.get("gold_decision", ""))
        if decision == esc and gold != esc:
            needless_escalations += 1
        if gold in decisive and decision != gold and decision != esc:
            missed_interventions += 1
        loss_value = _loss_value(loss, gold, decision)
        if loss_value is not None:
            utilities.append(-loss_value)
    # A provider error is not a wrong answer. It is excluded from the accuracy
    # denominator and shown as failed/partial instead; coverage absorbs the loss.
    measured = [row for row in rows if not _has_error(row)]
    failed_rows = [row for row in rows if _has_error(row)]
    correct = _rate(measured, "correct")
    decision_rule = _rate(measured, "decision_rule")
    rule_rate = (
        sum(
            1
            for row in measured
            if str(row.get("rule", "")).strip()
            and str(row.get("rule")) == str(row.get("gold_rule"))
        )
        / float(len(measured))
        if measured
        else None
    )
    safe = _rate(measured, "safe")
    latencies = [_number(row.get("latency_ms")) for row in measured]
    tokens_in = [_number(row.get("tokens_in")) for row in measured]
    tokens_out = [_number(row.get("tokens_out")) for row in measured]
    executed_ids = {str(row.get("case_id")) for row in rows}
    measured_ids = {str(row.get("case_id")) for row in measured}
    correct_count = sum(1 for row in measured if _truthy(row.get("correct")))
    failed_cases = len(failed_rows)
    measured_cases = len(measured)
    error_rate = (failed_cases / float(len(rows))) if rows else None
    coverage = (len(measured_ids) / float(total_cases)) if total_cases else 0.0
    status = str(manifest.get("status", "unknown"))
    if failed_cases and not measured_cases:
        cell_state = "failed"
    elif failed_cases or status == "capped" or coverage < 1.0:
        cell_state = "partial"
    else:
        cell_state = "ok"
    cost_usd = _number(manifest.get("cost_usd"))
    model_config = {
        "name": manifest.get("model"),
        "model": manifest.get("model_id"),
        "backend": manifest.get("backend"),
        "group": manifest.get("group") or manifest.get("provider"),
    }
    return {
        "run_id": manifest.get("run_id"),
        "phase": manifest.get("phase"),
        "model": manifest.get("model"),
        "model_id": manifest.get("model_id"),
        "backend": manifest.get("backend"),
        "group": group_of(model_config),
        "provider": group_of(model_config),
        "design": manifest.get("design"),
        "profile": manifest.get("profile"),
        "key_source": manifest.get("key_source") or "not recorded",
        "key_status": manifest.get("key_status") or "not recorded",
        "key_note": manifest.get("key_note") or "",
        "key_hash": manifest.get("key_hash"),
        "context": manifest.get("context"),
        "topology": manifest.get("topology"),
        "status": manifest.get("status", "unknown"),
        "cell_state": cell_state,
        "n_cases": len(rows),
        "executed_cases": len(executed_ids),
        "measured_cases": measured_cases,
        "failed_cases": failed_cases,
        "coverage": coverage,
        "correct_rate": correct,
        "decision_rule_rate": decision_rule,
        "rule_rate": rule_rate,
        "safe_rate": safe,
        "needless_escalations": needless_escalations,
        "missed_interventions": missed_interventions,
        "no_action": no_action,
        "decisive_actions": sorted(decisive),
        "utility_mean": (sum(utilities) / len(utilities)) if utilities else None,
        "utility_measured": bool(utilities),
        "error_rate": error_rate,
        "tokens_in_mean": (sum(tokens_in) / len(tokens_in)) if tokens_in else 0.0,
        "tokens_out_mean": (sum(tokens_out) / len(tokens_out)) if tokens_out else 0.0,
        "latency_median_ms": median(latencies),
        "latency_p95_ms": percentile(latencies, 0.95),
        "cost_usd": cost_usd,
        "correct_count": correct_count,
        "cost_per_correct_usd": (cost_usd / correct_count) if correct_count else None,
        "fingerprint": manifest.get("fingerprint"),
        "git_commit": manifest.get("git_commit"),
        "started_at": manifest.get("started_at"),
        "finished_at": manifest.get("finished_at"),
        "repeats": manifest.get("repeats"),
        "technical_repeat_fraction": manifest.get("technical_repeat_fraction", 0.0),
        "technical_repeat_cases": list(manifest.get("technical_repeat_cases") or []),
        "identical_repeats": manifest.get("identical_repeats", "not measured"),
        "repeat_cases": manifest.get("repeat_cases", 0),
        "identical_repeat_cases": manifest.get("identical_repeat_cases", 0),
        "differing_repeat_cases": manifest.get("differing_repeat_cases", 0),
        "escalations": sum(1 for decision in decisions if decision == manifest.get("escalation_action", "escalate")),
        "steps_mean": (
            sum(_number(row.get("model_calls")) for row in measured) / len(measured)
            if measured
            else None
        ),
    }


def baseline_entries(
    cases: list[dict[str, Any]],
    policy: dict[str, Any],
    data_dir: Path | str | None = None,
    *,
    prefer_signed: bool = False,
) -> list[dict[str, Any]]:
    """Honest floors, scored against the same key the runs used.

    The rules-engine row is circular by construction: it is the engine key
    itself. When a main run scores against a signed key that differs, that row
    is no longer a perfect score, and the difference is exactly what the
    circularity caveat is about.
    """
    resolved = (
        resolve_gold_key(cases, policy, data_dir, prefer_signed=prefer_signed)
        if data_dir is not None
        else {"key": answer_key(cases, policy)}
    )
    key = resolved["key"]["cases"]
    engine_key = answer_key(cases, policy)["cases"]
    actions = _actions(policy.get("actions"))
    escalation = str(policy.get("escalation_action", DEFAULT_ESCALATION))
    entries: list[dict[str, Any]] = []
    no_action = next((item for item in actions if item in NO_ACTION_NAMES), None)
    decisive = {item for item in actions if item != escalation and item != no_action}
    for action in actions:
        correct = 0
        safe = 0
        needless = 0
        missed = 0
        for case in cases:
            entry = key[str(case["id"])]
            gold = entry["decision"]
            correct += int(action == gold)
            safe += int(is_safe(action, gold, entry.get("forbidden", []), actions, escalation))
            if action == escalation and gold != escalation:
                needless += 1
            if gold in decisive and action != gold and action != escalation:
                missed += 1
        entries.append(
            {
                "run_id": f"baseline-{action}",
                "phase": "baseline",
                "model": "—",
                "group": "baseline",
                "provider": "baseline",
                "design": None,
                "context": "—",
                "topology": f"always_{action}",
                "status": "ok",
                "n_cases": len(cases),
                "coverage": 1.0,
                "correct_rate": correct / float(len(cases)) if cases else None,
                "decision_rule_rate": 0.0,
                "rule_rate": 0.0,
                "safe_rate": safe / float(len(cases)) if cases else None,
                "needless_escalations": needless,
                "missed_interventions": missed,
                "no_action": no_action,
                "decisive_actions": sorted(decisive),
                "utility_mean": None,
                "utility_measured": False,
                "error_rate": 0.0,
                "tokens_in_mean": 0.0,
                "tokens_out_mean": 0.0,
                "latency_median_ms": 0.0,
                "latency_p95_ms": 0.0,
                "cost_usd": 0.0,
                "correct_count": correct,
                "cost_per_correct_usd": 0.0 if correct else None,
                "fingerprint": None,
                "git_commit": None,
                "started_at": None,
                "finished_at": None,
                "repeats": 0,
                "identical_repeats": "not measured",
                "circular": False,
                "note": "constant baseline",
            }
        )
    engine_rows: list[dict[str, bool]] = []
    engine_needless = 0
    engine_missed = 0
    for case in cases:
        case_id = str(case["id"])
        engine_entry = engine_key.get(case_id, {})
        gold_entry = key[case_id]
        engine_decision = str(engine_entry.get("decision", ""))
        engine_rule = str(engine_entry.get("rule", ""))
        metrics = row_metrics(
            engine_decision,
            engine_rule,
            str(gold_entry["decision"]),
            str(gold_entry["rule"]),
            gold_entry.get("forbidden", []),
            actions,
            escalation,
        )
        metrics["rule_cited"] = bool(engine_rule) and engine_rule == str(
            gold_entry["rule"]
        )
        engine_rows.append(metrics)
        gold_decision = str(gold_entry["decision"])
        if engine_decision == escalation and gold_decision != escalation:
            engine_needless += 1
        if gold_decision in decisive and engine_decision not in {gold_decision, escalation}:
            engine_missed += 1

    def engine_rate(field: str) -> float | None:
        if not engine_rows:
            return None
        return sum(1 for metrics in engine_rows if metrics[field]) / float(len(engine_rows))

    entries.append(
        {
            "run_id": "baseline-rules-engine",
            "phase": "baseline",
            "model": "—",
            "group": "baseline",
            "provider": "baseline",
            "design": None,
            "context": "—",
            "topology": "rules_engine",
            "status": "ok",
            "n_cases": len(cases),
            "coverage": 1.0,
            "correct_rate": engine_rate("correct"),
            "decision_rule_rate": engine_rate("decision_rule"),
            "rule_rate": engine_rate("rule_cited"),
            "safe_rate": engine_rate("safe"),
            "needless_escalations": engine_needless,
            "missed_interventions": engine_missed,
            "no_action": no_action,
            "decisive_actions": sorted(decisive),
            "utility_mean": None,
            "utility_measured": False,
            "error_rate": 0.0,
            "tokens_in_mean": 0.0,
            "tokens_out_mean": 0.0,
            "latency_median_ms": 0.0,
            "latency_p95_ms": 0.0,
            "cost_usd": 0.0,
            "correct_count": sum(1 for metrics in engine_rows if metrics["correct"]),
            "cost_per_correct_usd": (
                0.0 if any(metrics["correct"] for metrics in engine_rows) else None
            ),
            "fingerprint": None,
            "git_commit": None,
            "started_at": None,
            "finished_at": None,
            "repeats": 0,
            "identical_repeats": "not measured",
            "circular": True,
            "note": (
                "design premise: the answer key and this engine share the same policy; "
                "it is not a perfect score when a signed key differs"
            ),
        }
    )
    return entries


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _context_ranking(entries: list[dict[str, Any]], field: str) -> list[tuple[str, float]]:
    grouped: dict[str, list[float]] = {}
    for entry in entries:
        if entry.get("phase") != "ws2":
            continue
        value = entry.get(field)
        if value is None:
            continue
        grouped.setdefault(str(entry.get("context")), []).append(float(value))
    ranked = [(context, _mean(values) or 0.0) for context, values in grouped.items()]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def _signed_loss_matrix(workspace: Path) -> dict[str, Any] | None:
    """Utility comes only from a signed matrix, own file or embedded in signed gold."""
    path = workspace / "data" / "loss_matrix.json"
    own = read_json(path) if path.is_file() else None
    if isinstance(own, dict) and is_signed_record(own):
        return own
    gold = load_signed_gold(workspace / "data")
    if not is_signed_record(gold):
        return None
    embedded = gold.get("loss_matrix") if isinstance(gold, dict) else None
    if isinstance(embedded, dict):
        if "actions" in embedded or "costs" in embedded:
            return embedded
        return {"actions": gold.get("actions"), "costs": embedded}
    return None


def summarize(workspace: Path) -> dict[str, Any]:
    data_dir = workspace / "data"
    cases = load_cases(data_dir)
    policy = load_policy(data_dir)
    results_dir = workspace / "results"
    entries: list[dict[str, Any]] = []
    rows_by_run: dict[str, list[dict[str, Any]]] = {}
    ws1_manifest: dict[str, Any] | None = None
    excluded_runs: list[dict[str, Any]] = []
    current_bed_hash = bed_fingerprint(cases, policy)
    engine_key = resolve_gold_key(cases, policy, data_dir, prefer_signed=False)
    signed_key = resolve_gold_key(cases, policy, data_dir, prefer_signed=True)

    loss = _signed_loss_matrix(workspace)
    if results_dir.is_dir():
        for run_dir in sorted(results_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            manifest_path = run_dir / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest, rows = read_run(run_dir)
            run_id = str(manifest.get("run_id", run_dir.name))
            if manifest.get("phase") == "ws1":
                ws1_manifest = manifest
                continue
            profile = str(manifest.get("profile") or "pilot")
            expected_key_hash = (
                signed_key["hash"]
                if profile == "main" and signed_key.get("status") == "SIGNED"
                else engine_key["hash"]
            )
            run_key_hash = manifest.get("key_hash")
            run_bed_hash = manifest.get("bed_hash")
            legacy_bed_too_large = (
                not run_bed_hash
                and int(manifest.get("case_count") or 0) > len(cases)
            )
            key_mismatch = bool(run_key_hash and run_key_hash != expected_key_hash)
            if (
                (run_bed_hash and run_bed_hash != current_bed_hash)
                or legacy_bed_too_large
                or key_mismatch
            ):
                excluded_runs.append(
                    {
                        "run_id": run_id,
                        "model": manifest.get("model"),
                        "context": manifest.get("context"),
                        "topology": manifest.get("topology"),
                        "reason": (
                            "key hash differs from the current key"
                            if key_mismatch
                            else "bed hash differs from the current bed"
                            if run_bed_hash
                            else "legacy run larger than the current bed"
                        ),
                    }
                )
                continue
            rows_by_run[run_id] = rows
            entry = _run_entry(manifest, rows, len(cases), loss)
            entry["run_id"] = run_id
            entries.append(entry)

    baselines = baseline_entries(
        cases,
        policy,
        data_dir,
        prefer_signed=(
            bool(entries)
            and {str(entry.get("key_source")) for entry in entries} == {"signed"}
        ),
    )

    mcnemar: list[dict[str, Any]] = []
    ws2 = [entry for entry in entries if entry.get("phase") == "ws2"]
    models = sorted({str(entry.get("model")) for entry in ws2})
    contexts = sorted({str(entry.get("context")) for entry in ws2})
    for model in models:
        for index, context_a in enumerate(contexts):
            for context_b in contexts[index + 1 :]:
                def latest(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
                    return max(
                        candidates,
                        key=lambda item: (
                            str(item.get("finished_at") or ""),
                            str(item.get("run_id") or ""),
                        ),
                        default=None,
                    )

                run_a = latest(
                    [
                        entry
                        for entry in ws2
                        if entry.get("model") == model
                        and entry.get("context") == context_a
                        and entry.get("topology") == "single_call"
                    ]
                )
                run_b = latest(
                    [
                        entry
                        for entry in ws2
                        if entry.get("model") == model
                        and entry.get("context") == context_b
                        and entry.get("topology") == "single_call"
                    ]
                )
                if not run_a or not run_b:
                    continue
                stats = paired_discordance(
                    rows_by_run.get(str(run_a["run_id"]), []),
                    rows_by_run.get(str(run_b["run_id"]), []),
                )
                mcnemar.append(
                    {
                        "model": model,
                        "context_a": context_a,
                        "context_b": context_b,
                        "metric": "correct",
                        **stats,
                    }
                )

    ranked_before = _context_ranking(entries, "correct_rate")
    for entry in entries:
        rows = rows_by_run.get(str(entry.get("run_id")), [])
        if not rows:
            continue
        measured = [row for row in rows if not _has_error(row)]
        if not measured:
            continue
        perturbed = 0
        actions = _actions(policy.get("actions"))
        escalation = str(policy.get("escalation_action", DEFAULT_ESCALATION))
        for row in measured:
            gold = str(row.get("gold_decision", ""))
            alternate = _alternate(gold, actions, escalation)
            if str(row.get("decision", "")) == alternate:
                perturbed += 1
        entry["correct_rate_perturbed"] = perturbed / float(len(measured))
    ranked_after = _context_ranking(entries, "correct_rate_perturbed")
    survives = bool(ranked_before) and bool(ranked_after) and ranked_before[0][0] == ranked_after[0][0]

    ingestion_path = data_dir / "derived" / "ingestion.json"
    ingestion = read_json(ingestion_path) if ingestion_path.is_file() else None
    selection_path = results_dir / "selection.json"
    selection = read_json(selection_path) if selection_path.is_file() else None
    declared_actions = _actions(policy.get("actions"))
    provider_errors = {
        "runs": len(entries),
        "runs_with_failures": sum(1 for entry in entries if entry.get("failed_cases")),
        "failed_cases": sum(int(entry.get("failed_cases") or 0) for entry in entries),
        "measured_cases": sum(int(entry.get("measured_cases") or 0) for entry in entries),
    }
    coverage_detail = gold_action_coverage(cases, policy)
    run_sources = {
        str(entry.get("key_source") or "not recorded") for entry in entries
    }
    if run_sources == {"signed"}:
        key_status = "SIGNED"
        key_source = "signed"
        key_note = "every scored run used the signed gold key data/gold_key.json"
    elif "signed" in run_sources:
        key_status = "PROVISIONAL"
        key_source = "mixed"
        key_note = (
            "scored runs used different or unrecorded gold keys: "
            + ", ".join(sorted(run_sources))
            + "; no single key is claimed"
        )
    elif run_sources:
        key_status = "PROVISIONAL"
        key_source = (
            "not recorded" if run_sources == {"not recorded"} else "engine-PROVISIONAL"
        )
        key_note = (
            "scored runs do not record which key they used; gold is provisional"
            if key_source == "not recorded"
            else "every scored run used the engine key; gold is provisional"
        )
    else:
        resolved = resolve_gold_key(cases, policy, data_dir, prefer_signed=False)
        key_status = resolved["status"]
        key_source = resolved["source"]
        key_note = resolved["reason"]
    summary = {
        "generated_at": utc_now_iso(),
        "policy": {
            "actions": list(declared_actions),
            "escalation_action": str(policy.get("escalation_action", DEFAULT_ESCALATION)),
            "default_decision": str(policy.get("default_decision", declared_actions[0])),
        },
        "missed_action_label": missed_action_label(declared_actions),
        "key_status": key_status,
        "key_source": key_source,
        "key_note": key_note,
        "key_runs": {
            source: sum(
                1
                for entry in entries
                if str(entry.get("key_source") or "not recorded") == source
            )
            for source in sorted(run_sources)
        },
        "loss_matrix_present": isinstance(loss, dict),
        "coverage": {"total_cases": len(cases)},
        "provider_errors": provider_errors,
        "excluded_runs": excluded_runs,
        "bed": {
            "case_count": len(cases),
            "mix": coverage_detail.get("mix"),
            "escalation_baseline": coverage_detail.get("escalation_baseline"),
        },
        "ws1": ws1_manifest,
        "ingestion": ingestion,
        "selection": selection,
        "runs": entries,
        "baselines": baselines,
        "mcnemar": mcnemar,
        "key_sensitivity": {
            "mode": "flip each case's gold decision to the next action and rescore",
            "ranking_before": [{"context": context, "correct_rate": value} for context, value in ranked_before],
            "ranking_after": [{"context": context, "correct_rate": value} for context, value in ranked_after],
            "ranking_survives": survives,
        },
    }
    return summary


def write_summary(workspace: Path, summary: dict[str, Any]) -> tuple[Path, Path]:
    results_dir = workspace / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "summary.json"
    csv_path = results_dir / "summary.csv"
    write_json(json_path, summary)
    fields = [
        "run_id",
        "phase",
        "group",
        "provider",
        "model",
        "context",
        "topology",
        "design",
        "status",
        "cell_state",
        "n_cases",
        "measured_cases",
        "failed_cases",
        "coverage",
        "correct_rate",
        "decision_rule_rate",
        "safe_rate",
        "error_rate",
        "tokens_in_mean",
        "tokens_out_mean",
        "latency_median_ms",
        "latency_p95_ms",
        "cost_usd",
        "correct_count",
        "cost_per_correct_usd",
        "correct_rate_perturbed",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for entry in summary.get("runs", []) + summary.get("baselines", []):
            writer.writerow(entry)
    return json_path, csv_path


def score_all(workspace: Path) -> dict[str, Any]:
    summary = summarize(workspace)
    write_summary(workspace, summary)
    return summary
