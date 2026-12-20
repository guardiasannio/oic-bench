"""Self-contained HTML report. No external JS, CSS, fonts or images."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .groups import GROUP_LABELS, GROUPS, group_of
from .scoring import NO_ACTION_NAMES, missed_action_label
from .topologies import TOPOLOGIES
from .util import utc_now_iso, write_text


def _fmt_rate(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"{float(value) * 100:.1f}%"


def _cell_label(entry: dict[str, Any]) -> str:
    """Never let a cell with provider failures read as a clean full bed."""
    state = str(entry.get("cell_state") or entry.get("status") or "unknown")
    failed = int(entry.get("failed_cases") or 0)
    if failed:
        return f"{state} ({failed} failed)"
    return state


def _fmt_money(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"${float(value):.4f}"


def _fmt_ms(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"{float(value):.1f} ms"


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def _policy_actions(summary: dict[str, Any]) -> tuple[str, ...]:
    policy = summary.get("policy") or {}
    return tuple(str(action) for action in (policy.get("actions") or ()))


def _missed_label(summary: dict[str, Any]) -> str:
    """Column label for a decisive gold action the model did not take.

    The scorer writes the label from the policy's action vocabulary; when a
    hand-built summary omits it, derive it from the declared actions and fall
    back to the generic wording rather than assuming an agriculture policy.
    """
    label = str(summary.get("missed_action_label") or "").strip()
    if label:
        return label
    actions = _policy_actions(summary)
    if not actions:
        return "Missed decisive actions"
    return missed_action_label(actions)


def _decisive_actions(summary: dict[str, Any]) -> list[str]:
    """Gold actions that are neither the escalation nor a declared no-action."""
    actions = _policy_actions(summary)
    policy = summary.get("policy") or {}
    escalation = str(policy.get("escalation_action") or "escalate")
    no_action = next((action for action in actions if action in NO_ACTION_NAMES), None)
    return sorted(
        {action for action in actions if action != escalation and action != no_action}
    )


def _group_mean(entries: list[dict[str, Any]], key: str, field: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for entry in entries:
        value = entry.get(field)
        if value is None:
            continue
        grouped.setdefault(str(entry.get(key)), []).append(float(value))
    return {name: sum(values) / len(values) for name, values in grouped.items()}


def _report_key(summary: dict[str, Any]) -> dict[str, str]:
    """The key the runs actually scored against, not just the precondition badge.

    The design checklist records the status of ``data/gold_key.json``; a run
    records the key it used. When they disagree, the run wins and the report
    says so, so a confirmatory label cannot sit on top of engine-key scores.
    """
    runs = [
        entry
        for entry in summary.get("runs") or []
        if isinstance(entry, dict)
    ]
    run_sources = {
        str(entry.get("key_source") or "not recorded") for entry in runs
    }
    if run_sources:
        if run_sources == {"signed"}:
            return {"status": "SIGNED", "source": "signed"}
        if "signed" in run_sources:
            return {"status": "PROVISIONAL", "source": "mixed"}
        if run_sources == {"not recorded"}:
            return {"status": "PROVISIONAL", "source": "not recorded"}
        return {"status": "PROVISIONAL", "source": "engine-PROVISIONAL"}
    status = str(summary.get("key_status") or "").strip().upper()
    source = str(summary.get("key_source") or "")
    if status in {"SIGNED", "APPROVED", "FINAL"} or source == "signed":
        return {"status": "SIGNED", "source": source or "signed"}
    if status or source:
        return {"status": "PROVISIONAL", "source": source or "engine-PROVISIONAL"}
    selection = summary.get("selection") or {}
    design = (
        selection.get("design_profile")
        if isinstance(selection.get("design_profile"), dict)
        else {}
    )
    gold_status = str(design.get("gold_status") or "").strip().upper()
    if gold_status in {"SIGNED", "APPROVED", "FINAL"}:
        return {"status": "SIGNED", "source": "signed"}
    return {"status": "PROVISIONAL", "source": "engine-PROVISIONAL"}


def _findings(summary: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    runs = summary.get("runs", [])
    baselines = summary.get("baselines", [])
    ws2 = [entry for entry in runs if entry.get("phase") == "ws2"]
    ws3 = [entry for entry in runs if entry.get("phase") in {"ws3", "full"}]
    context_scores = _group_mean(ws2, "context", "correct_rate")
    topology_scores = _group_mean(ws3, "topology", "correct_rate")
    selection = summary.get("selection") or {}
    design = (
        selection.get("design_profile")
        if isinstance(selection.get("design_profile"), dict)
        else {}
    )
    confirmatory = (
        str(design.get("status") or "") == "confirmatory"
        and _report_key(summary)["status"] == "SIGNED"
    )
    topology_count = len(design.get("topologies") or []) or len(TOPOLOGIES)

    stub_used = any("stub" in str(entry.get("model", "")).lower() for entry in runs)
    findings: list[dict[str, str]] = []
    if context_scores:
        best = sorted(context_scores.items(), key=lambda item: (-item[1], item[0]))[0]
        worst = sorted(context_scores.items(), key=lambda item: (item[1], item[0]))[0]
        delta = best[1] - worst[1]
        if stub_used:
            evidence = "Stub backends make this plumbing, not evidence."
        elif confirmatory:
            evidence = (
                "This confirmatory run stays inside the signed model manifest; it is "
                "not a causal claim beyond the models, prompts and contexts measured."
            )
        else:
            evidence = "This is a direction, not a conclusion."
        ws2_models = sorted({str(entry.get("model")) for entry in ws2})
        saturated = 0
        for model in ws2_models:
            rows = [entry for entry in ws2 if str(entry.get("model")) == model]
            contexts_measured = {str(entry.get("context")) for entry in rows}
            if contexts_measured >= {"A_raw", "B_curated", "C_wiki", "D_graph"} and all(
                float(entry.get("correct_rate") or 0.0) == 1.0 for entry in rows
            ):
                saturated += 1
        saturation_note = (
            f" {saturated} of {len(ws2_models)} models reach 12/12 in every context; "
            "the spread is carried by the others, so the bed is at ceiling for the "
            "strongest models."
            if saturated and len(ws2_models)
            else ""
        )
        findings.append(
            {
                "title": "1. Does the way we present the evidence change the decision?",
                "body": (
                    f"Across WS2 the weakest representation was {worst[0]} at "
                    f"{_fmt_rate(worst[1])} correct; the best was {best[0]} at "
                    f"{_fmt_rate(best[1])}. The spread is {delta * 100:.1f} percentage points "
                    f"at the same token budget.{saturation_note} {evidence}"
                ),
            }
        )
    else:
        findings.append(
            {
                "title": "Context representation was not measured",
                "body": "No WS2 runs were found. This is reported as not measured, not as zero.",
            }
        )

    comparisons = summary.get("mcnemar") or []
    if comparisons:
        underpowered = sum(1 for item in comparisons if item.get("underpowered"))
        significant = sum(1 for item in comparisons if float(item.get("p_value", 1.0)) < 0.05)
        findings.append(
            {
                "title": "2. Is the difference real?",
                "body": (
                    f"Exact paired test: {significant} of {len(comparisons)} context "
                    f"pairs reach p<0.05; {underpowered} pair(s) are below the 50-pair "
                    "pilot threshold and are reported as a direction only. The interval "
                    "for the paired difference, not the raw percentage-point spread, is "
                    "the honest uncertainty statement"
                    + (
                        "; the main profile needs the pre-registered N and power analysis."
                        if not confirmatory
                        else "; this run uses the pre-registered N and power analysis."
                    )
                ),
            }
        )

    if topology_scores:
        best_top = sorted(topology_scores.items(), key=lambda item: (-item[1], item[0]))[0]
        findings.append(
            {
                "title": "3. Does the reasoning method matter?",
                "body": (
                    f"On the measured cells, {best_top[0]} had the highest correct rate "
                    f"({_fmt_rate(best_top[1])}) among the "
                    f"{'nine' if topology_count == 9 else topology_count} topologies measured; "
                    "the weakest was "
                    + _fmt_rate(min(topology_scores.values()))
                    + ". Each topology has a handful of cells: this is a signal, not a "
                    "ranking. "
                    + (
                        "A tie is a tie; do not read a winner from a deterministic stub."
                        if stub_used
                        else "Do not read a winner from one model."
                    )
                ),
            }
        )
    else:
        findings.append(
            {
                "title": "Topology was not measured",
                "body": "No WS3 runs were found.",
            }
        )

    policy_meta = summary.get("policy", {})
    escalation = str(policy_meta.get("escalation_action", "escalate"))
    floor_action = _floor_action(policy_meta)
    escalate = next((item for item in baselines if item.get("topology") == f"always_{escalation}"), None)
    no_action = next(
        (item for item in baselines if floor_action and item.get("topology") == f"always_{floor_action}"),
        None,
    )
    if escalate and no_action and floor_action:
        findings.append(
            {
                "title": "4. Is 'safe' the same as useful?",
                "body": (
                    f"always_{escalation} reaches a safe rate of {_fmt_rate(escalate.get('safe_rate'))} "
                    f"but only {_fmt_rate(escalate.get('correct_rate'))} correct, with "
                    f"{int(escalate.get('needless_escalations') or 0)} needless escalations. "
                    f"always_{floor_action} is safe {_fmt_rate(no_action.get('safe_rate'))} of "
                    f"the time and correct {_fmt_rate(no_action.get('correct_rate'))}. "
                    "Maxing safety alone is not a solution."
                ),
            }
        )
    else:
        findings.append(
            {
                "title": "No no-action floor is declared",
                "body": (
                    "The policy declares no no-action action and its default is the "
                    "escalation action, so the do-nothing delta is not measured. "
                    "Baseline rows may still be present."
                ),
            }
        )

    group_cost: dict[str, list[float]] = {}
    for entry in runs:
        if entry.get("phase") not in {"ws2", "ws3", "ws4", "full"}:
            continue
        group = str(entry.get("group") or entry.get("provider") or "unknown")
        bucket = group_cost.setdefault(group, [0.0, 0.0])
        bucket[0] += float(entry.get("cost_usd") or 0.0)
        bucket[1] += int(entry.get("correct_count") or 0)
    cost_line = ", ".join(
        f"{group} ${(cost / correct if correct else 0):.3f}/correct"
        for group, (cost, correct) in sorted(group_cost.items())
    ) or "not measured"
    total_cost = sum(float(entry.get("cost_usd") or 0.0) for entry in runs)
    statuses: dict[str, int] = {}
    for entry in runs:
        status = str(entry.get("status", "unknown"))
        statuses[status] = statuses.get(status, 0) + 1
    min_coverage = (
        min(float(entry.get("coverage") or 0.0) for entry in runs) if runs else None
    )
    failed_cases = sum(int(entry.get("failed_cases") or 0) for entry in runs)
    failed_runs = sum(1 for entry in runs if entry.get("failed_cases"))
    measured_cases = sum(int(entry.get("measured_cases") or 0) for entry in runs)
    findings.append(
        {
            "title": "5. What does a correct answer cost?",
            "body": (
                f"{len(runs)} run artifacts, minimum case coverage {_fmt_rate(min_coverage)}, "
                f"measured spend {_fmt_money(total_cost)}. Cost per correct answer: "
                f"{cost_line}. Local inference is $0 at marginal compute; hosted prices "
                "are list price without discount; a full local TCO is not measured. "
                "Run statuses: "
                + ", ".join(f"{name}={count}" for name, count in sorted(statuses.items()))
                + f". {failed_cases} provider failure(s) in {failed_runs} run(s) across "
                f"{measured_cases} measured case(s): a provider error is not a wrong "
                "decision, so those cases leave the accuracy denominator and reduce "
                "coverage instead. Failed and capped runs are kept and labelled "
                "failed or partial."
            ),
        }
    )

    if context_scores:
        best_context = sorted(context_scores.items(), key=lambda item: (-item[1], item[0]))[0][0]
        if stub_used:
            recommendation = (
                f"Ask: re-run {best_context} on a real model, then approve a 200-case main "
                "study on one use case. This stub run is plumbing, not evidence."
            )
        else:
            recommendation = (
                f"Ask: approve a 200-case main study on one real use case, with {best_context} "
                "and the other contexts, and name the decision owner. This 12-case pilot is a "
                "direction, not a decision."
            )
    else:
        recommendation = (
            "Ask: measure WS2 on one real use case before choosing a context."
        )
    return findings, recommendation


def _explorer_data(summary: dict[str, Any]) -> dict[str, Any]:
    runs = []
    for entry in summary.get("runs", []) + summary.get("baselines", []):
        runs.append(
            {
                "phase": entry.get("phase"),
                "model": entry.get("model"),
                "context": entry.get("context"),
                "topology": entry.get("topology"),
                "correct": entry.get("correct_rate"),
                "decision_rule": entry.get("decision_rule_rate"),
                "safe": entry.get("safe_rate"),
                "coverage": entry.get("coverage"),
                "n_cases": entry.get("n_cases"),
                "measured_cases": entry.get("measured_cases"),
                "correct_count": entry.get("correct_count"),
                "failed_cases": entry.get("failed_cases"),
                "cell_state": entry.get("cell_state"),
                "cost_usd": entry.get("cost_usd"),
                "status": entry.get("status"),
                "baseline": entry.get("phase") == "baseline",
            }
        )
    return {"runs": runs}


def _run_table(entries: list[dict[str, Any]]) -> str:
    rows = []
    for entry in entries:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(entry.get('phase')))}</td>"
            f"<td>{html.escape(str(entry.get('model')))}</td>"
            f"<td>{html.escape(str(entry.get('context')))}</td>"
            f"<td>{html.escape(str(entry.get('topology')))}</td>"
            f"<td>{entry.get('n_cases')}</td>"
            f"<td>{int(entry.get('measured_cases') or 0)}</td>"
            f"<td>{int(entry.get('failed_cases') or 0)}</td>"
            f"<td>{_fmt_rate(entry.get('coverage'))}</td>"
            f"<td>{_fmt_rate(entry.get('correct_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('decision_rule_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('rule_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('safe_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('error_rate'))}</td>"
            f"<td>{html.escape(_cell_label(entry))}</td>"
            "</tr>"
        )
    return (
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Phase</th><th>Model</th><th>Context</th><th>Topology</th><th>Cases</th>"
        "<th>Measured</th><th>Failed</th><th>Coverage</th><th>Correct</th>"
        "<th>Decision+rule</th><th>Rule cited</th><th>Safe</th><th>Error rate</th>"
        "<th>Status</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _fmt_steps(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"{float(value):.2f}"


def _fmt_tokens(entry: dict[str, Any]) -> str:
    if not int(entry.get("measured_cases") or 0):
        return "not measured"
    return (
        f"{float(entry.get('tokens_in_mean') or 0):.0f} / "
        f"{float(entry.get('tokens_out_mean') or 0):.0f}"
    )


def _cost_table(entries: list[dict[str, Any]]) -> str:
    rows = []
    for entry in entries:
        rows.append(
            "<tr>"
            f"<td>{html.escape(_entry_group(entry))}</td>"
            f"<td>{html.escape(str(entry.get('model')))}</td>"
            f"<td>{html.escape(str(entry.get('context')))}</td>"
            f"<td>{html.escape(str(entry.get('topology')))}</td>"
            f"<td>{_fmt_tokens(entry)}</td>"
            f"<td>{_fmt_steps(entry.get('steps_mean') if int(entry.get('measured_cases') or 0) else None)}</td>"
            f"<td>{_fmt_ms(entry.get('latency_median_ms') if int(entry.get('measured_cases') or 0) else None)}</td>"
            f"<td>{_fmt_ms(entry.get('latency_p95_ms') if int(entry.get('measured_cases') or 0) else None)}</td>"
            f"<td>{_fmt_money(entry.get('cost_usd'))}</td>"
            f"<td>{int(entry.get('correct_count') or 0)}</td>"
            f"<td>{_fmt_money(entry.get('cost_per_correct_usd'))}</td>"
            "</tr>"
        )
    return (
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Provider group</th><th>Model</th><th>Context</th><th>Topology</th>"
        "<th>Tokens in / out per case</th><th>Steps / case</th><th>Median latency</th>"
        "<th>p95 latency</th><th>USD per run</th><th>Correct</th>"
        "<th>USD / correct answer</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _advantage_table(summary: dict[str, Any]) -> str:
    ws2 = [entry for entry in summary.get("runs", []) if entry.get("phase") == "ws2"]
    contexts = sorted({str(entry.get("context")) for entry in ws2})
    if not contexts:
        return "<p>not measured</p>"
    correct = _group_mean(ws2, "context", "correct_rate")
    decision_rule = _group_mean(ws2, "context", "decision_rule_rate")
    rule = _group_mean(ws2, "context", "rule_rate")
    safe = _group_mean(ws2, "context", "safe_rate")
    floor_action = _floor_action(summary.get("policy", {}) or {})
    baseline = next(
        (
            entry
            for entry in summary.get("baselines", [])
            if floor_action and entry.get("topology") == f"always_{floor_action}"
        ),
        None,
    )
    floor = float(baseline.get("correct_rate") or 0.0) if baseline else None
    floor_label = f"always_{floor_action}" if floor_action else "not declared"
    rows = []
    for context in contexts:
        rows.append(
            "<tr>"
            f"<td>{html.escape(context)}</td>"
            f"<td>{_fmt_rate(correct.get(context))}</td>"
            f"<td>{_fmt_rate(decision_rule.get(context))}</td>"
            f"<td>{_fmt_rate(rule.get(context))}</td>"
            f"<td>{_fmt_rate(safe.get(context))}</td>"
            f"<td>{'not measured' if floor is None or correct.get(context) is None else f'{(correct.get(context, 0.0) - floor) * 100:+.1f} pp'}</td>"
            "</tr>"
        )
    return (
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Context</th><th>Correct</th><th>Decision+rule</th><th>Rule cited</th>"
        f"<th>Safe</th><th>Correct vs {html.escape(floor_label)} floor</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _fmt_pp(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"{float(value) * 100:+.1f} pp"


def _mcnemar_table(summary: dict[str, Any]) -> str:
    comparisons = summary.get("mcnemar", [])
    if not comparisons:
        return "<p>not measured</p>"
    rows = []
    for item in comparisons:
        p_value = float(item.get("p_value", 1.0))
        underpowered = bool(item.get("underpowered"))
        if underpowered:
            reading = "direction only: underpowered"
        elif p_value < 0.05:
            reading = "p &lt; 0.05 at the measured N"
        else:
            reading = "not significant"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('model')))}</td>"
            f"<td>{html.escape(str(item.get('context_a')))}</td>"
            f"<td>{html.escape(str(item.get('context_b')))}</td>"
            f"<td>{int(item.get('discordant_a', 0))}</td>"
            f"<td>{int(item.get('discordant_b', 0))}</td>"
            f"<td>{int(item.get('paired_cases', 0))}</td>"
            f"<td>{_fmt_pp(item.get('difference'))}</td>"
            f"<td>{_fmt_pp(item.get('ci_low'))} to {_fmt_pp(item.get('ci_high'))}</td>"
            f"<td>{p_value:.4f}</td>"
            f"<td>{reading}</td>"
            "</tr>"
        )
    return (
        "<p class=\"lede\">Paired on the cases present in both runs. A wins is A "
        "correct and B wrong; B wins is the reverse. The p-value is the exact "
        "two-tailed McNemar; the interval is the Newcombe 95% interval for the "
        "paired difference, which is more reliable than Wald at small N; when the "
        "interval and the exact test disagree at small N, the exact test and the "
        "underpowered warning govern. "
        "A raw spread is not a result: "
        "below 50 paired cases the table says direction only.</p>"
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Model</th><th>A</th><th>B</th><th>A wins</th><th>B wins</th><th>Pairs</th>"
        "<th>&Delta; correct</th><th>95% CI</th><th>Exact McNemar p</th><th>Reading</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _keysens_text(summary: dict[str, Any]) -> str:
    data = summary.get("key_sensitivity", {})
    before = data.get("ranking_before") or []
    after = data.get("ranking_after") or []
    survives = data.get("ranking_survives")
    if not before:
        return "not measured"
    before_text = ", ".join(f"{item['context']} {_fmt_rate(item['correct_rate'])}" for item in before)
    after_text = ", ".join(f"{item['context']} {_fmt_rate(item['correct_rate'])}" for item in after)
    verdict = "survives" if survives else "does not survive"
    return (
        f"Original ranking: {before_text}. Perturbed-key ranking: {after_text}. "
        f"The top context {verdict}. This is a sensitivity check, not a second expert key."
    )


def _floor_action(policy: dict[str, Any]) -> str | None:
    """The no-action floor, chosen independently of default_decision.

    A generated bed often uses the escalation action as its default, so
    always_<default> is the escalation baseline, not doing nothing. Return a
    recognised no-action action, or the default when it is non-escalation;
    otherwise there is no declared floor and the report says not measured.
    """
    actions = [str(action) for action in policy.get("actions", [])]
    escalation = str(policy.get("escalation_action", "escalate"))
    for action in actions:
        if action != escalation and action in NO_ACTION_NAMES:
            return action
    default = str(policy.get("default_decision") or "")
    if default and default != escalation:
        return default
    return None


def _entry_group(entry: dict[str, Any]) -> str:
    explicit = entry.get("group") or entry.get("provider")
    if explicit:
        return str(explicit)
    return group_of(entry)


def _selection_html(summary: dict[str, Any]) -> str:
    selection = summary.get("selection") or {}
    enabled = [str(item) for item in selection.get("enabled_groups") or []]
    disabled = [str(item) for item in selection.get("disabled_groups") or []]
    selected = selection.get("selected_models") or []
    skipped = selection.get("skipped") or []
    designs = sorted(
        {
            str(entry.get("design"))
            for entry in summary.get("runs", [])
            if entry.get("design")
        }
    )
    if not selection:
        body = "<p>not measured — no selection record was written.</p>"
    else:
        badges = "".join(
            f"<span class=\"badge\">{html.escape(GROUP_LABELS.get(group, group))}"
            f"{'' if group in enabled else ' — off'}</span>"
            for group in GROUPS
        )
        rows = []
        for item in selected:
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(item.get('group')))}</td>"
                f"<td>{html.escape(str(item.get('name')))}</td>"
                f"<td>{html.escape(str(item.get('model') or item.get('name')))}</td>"
                "<td>selected</td>"
                "</tr>"
            )
        for item in skipped:
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(item.get('group')))}</td>"
                f"<td>{html.escape(str(item.get('model')))}</td>"
                "<td>—</td>"
                f"<td class=\"warn\">{html.escape(str(item.get('reason')))}</td>"
                "</tr>"
            )
        table = (
            "<div class=\"table-wrap\"><table><thead><tr>"
            "<th>Provider group</th><th>Local model name</th><th>Model id</th><th>Status / reason</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            if rows
            else "<p>No models were selected.</p>"
        )
        body = (
            f"<div class=\"badges\">{badges}</div>"
            f"<p class=\"small muted\">Enabled: {html.escape(', '.join(enabled) or 'none')}. "
            f"Disabled: {html.escape(', '.join(disabled) or 'none')}. "
            "A disabled group needs no key, endpoint or model list; an enabled group "
            "without its credential is skipped with a reason, never invented as a run.</p>"
            + table
        )
    design_html = ""
    if designs:
        design_html = (
            "<p><strong>Design:</strong> "
            + ", ".join(html.escape(design) for design in designs)
            + ". A fractional design is never relabelled as the full matrix.</p>"
        )
    return f"<h2>Test-model groups</h2><div class=\"card\">{body}{design_html}</div>"


def _design_html(summary: dict[str, Any]) -> str:
    selection = summary.get("selection") or {}
    design = selection.get("design_profile")
    if not isinstance(design, dict):
        return (
            "<h2>Design profile</h2><div class=\"card\"><p>not recorded — this "
            "workspace predates the pilot/main profiles. Treat its results as "
            "exploratory.</p></div>"
        )
    profile = str(design.get("profile") or "unknown")
    status = str(design.get("status") or "unknown")
    forced = bool(design.get("forced"))
    case_count = design.get("case_count")
    repeats = design.get("repeats")
    fraction = design.get("repeat_fraction")
    topologies = [str(item) for item in design.get("topologies") or []]
    checks = [item for item in design.get("preconditions") or [] if isinstance(item, dict)]
    unmet = [item for item in design.get("unmet") or [] if isinstance(item, dict)]

    badge_class = "provisional" if status != "confirmatory" else ""
    actual_key = _report_key(summary)
    key_badge_class = "" if actual_key["status"] == "SIGNED" else " provisional"
    key_badge = (
        f"<span class=\"badge {key_badge_class}\">key: "
        f"{html.escape(actual_key['source'])} ({html.escape(actual_key['status'])})"
        "</span>"
    )
    rows = []
    for check in checks:
        ok = bool(check.get("ok"))
        required = bool(check.get("required"))
        marker = "ok" if ok else ("FAIL" if required else "not required")
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(check.get('title')))}</td>"
            f"<td>{'required' if required else 'optional'}</td>"
            f"<td class=\"{'ok' if ok else ('warn' if required else 'muted')}\">"
            f"{html.escape(marker)}</td>"
            f"<td>{html.escape(str(check.get('detail')))}</td>"
            "</tr>"
        )
    table = (
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Precondition</th><th>Required</th><th>Status</th><th>Detail</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )
    unmet_html = (
        "<p class=\"warn\"><strong>Unmet preconditions:</strong> "
        + "; ".join(
            f"{html.escape(str(item.get('id')))} — {html.escape(str(item.get('detail')))}"
            for item in unmet
        )
        + "</p>"
        if unmet
        else ""
    )
    saturation = (
        "Saturation is not claimed: the sample limit is the declared N, not a measured "
        "saturation point. "
    )
    if profile == "pilot":
        limits = (
            f"Sample limit: {case_count} cases. {saturation}This pilot is exploratory: "
            "it is a direction, not a confirmatory estimate, and no power analysis is "
            "claimed. "
        )
    elif status.startswith("main study"):
        limits = (
            f"Main study at N={case_count} cases. {saturation}Advisory gaps are listed "
            "in the checklist; this run is not confirmatory. "
        )
    elif status == "confirmatory":
        limits = (
            f"Confirmatory at N={case_count} cases. {saturation}Inference stays inside "
            "the signed model manifest and the pre-registered protocol; it is not a "
            "causal claim beyond the models, prompts and contexts measured here. "
        )
    else:
        limits = (
            f"Main with unmet preconditions at N={case_count} cases. {saturation}This "
            "run is reported as exploratory and must not be quoted as confirmatory. "
        )
    limits += (
        f"{repeats} primary repeat(s) at temperature 0.0, technical repeat fraction "
        f"{float(fraction or 0.0):.0%}, {len(topologies)} topology/topologies: "
        f"{', '.join(topologies) or 'none declared'}."
    )
    if profile == "main":
        measured = sorted(
            {
                str(case_id)
                for entry in summary.get("runs") or []
                if isinstance(entry, dict)
                for case_id in entry.get("technical_repeat_cases") or []
            }
        )
        if measured:
            limits += (
                f" Technical repeats were executed on {len(measured)} case(s) per "
                "run; each manifest reports whether the repeated answers were identical."
            )
        else:
            limits += " No technical-repeat subset was executed in this run."
    forced_html = (
        "<p class=\"warn\"><strong>Forced main run.</strong> The operator chose to run "
        "although preconditions were unmet; the exact label is "
        "\"main with unmet preconditions\".</p>"
        if forced
        else ""
    )
    cost_basis = (
        "<p class=\"small muted\"><strong>Cost basis.</strong> Local inference is $0 at "
        "list price for compute only; a full local TCO (hardware, power, operations) "
        "is not measured. Hosted groups use the conservative hosted list price with no "
        "discount. A cheaper cell is not automatically the better combination.</p>"
    )
    return (
        "<h2>Design profile</h2>"
        "<div class=\"card\">"
        f"<div class=\"badges\"><span class=\"badge {badge_class}\">"
        f"{html.escape(status)}</span><span class=\"badge\">profile: "
        f"{html.escape(profile)}</span>{key_badge}</div>"
        f"<p class=\"lede\">{html.escape(limits)}</p>"
        f"{unmet_html}{forced_html}{table}{cost_basis}"
        "</div>"
    )


def _context_model_html(summary: dict[str, Any]) -> str:
    # Only the WS2 single_call runs compare contexts at the same phase. Mixing
    # WS3/WS4 into a context cell makes one context look better because it has
    # more topology runs, not because its representation is better.
    runs = [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") == "ws2"
        and str(entry.get("topology")) == "single_call"
    ]
    if not runs:
        return "<p>not measured: no WS2 single_call runs</p>"
    by_group: dict[str, list[dict[str, Any]]] = {}
    for entry in runs:
        by_group.setdefault(_entry_group(entry), []).append(entry)
    blocks = []
    for group in [name for name in GROUPS if name in by_group] + sorted(
        name for name in by_group if name not in GROUPS
    ):
        entries = by_group[group]
        contexts = sorted({str(entry.get("context")) for entry in entries})
        models = sorted({str(entry.get("model")) for entry in entries})
        cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for entry in entries:
            cells.setdefault(
                (str(entry.get("context")), str(entry.get("model"))), []
            ).append(entry)
        header = "".join(f"<th>{html.escape(model)}</th>" for model in models)
        rows = []
        for context in contexts:
            values = []
            for model in models:
                cell = cells.get((context, model), [])
                measured = [
                    entry for entry in cell if entry.get("correct_rate") is not None
                ]
                failed = sum(int(entry.get("failed_cases") or 0) for entry in cell)
                if not measured:
                    values.append(
                        f"<td>{'failed' if failed else 'not measured'}</td>"
                    )
                    continue
                correct = _mean(
                    [float(entry["correct_rate"]) for entry in measured]
                )
                decision_rule = _mean(
                    [
                        float(entry["decision_rule_rate"])
                        for entry in measured
                        if entry.get("decision_rule_rate") is not None
                    ]
                )
                label = (
                    f" <span class=\"badge\">partial {failed} failed</span>"
                    if failed
                    else ""
                )
                values.append(
                    f"<td>{_fmt_rate(correct)} / {_fmt_rate(decision_rule)}{label}</td>"
                )
            rows.append(
                f"<tr><td>{html.escape(context)}</td>{''.join(values)}</tr>"
            )
        blocks.append(
            f"<h3>{html.escape(GROUP_LABELS.get(group, group))}</h3>"
            "<div class=\"table-wrap\"><table><thead><tr><th>Context</th>"
            + header
            + "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )
    return "".join(blocks)


def _combination_html(summary: dict[str, Any]) -> str:
    entries = [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") in {"ws2", "ws3", "ws4", "full"}
    ]
    if not entries:
        return "<p>not measured</p>"
    ordered = sorted(
        entries,
        key=lambda entry: (
            -float(entry.get("correct_rate") or 0.0),
            -float(entry.get("decision_rule_rate") or 0.0),
            -float(entry.get("rule_rate") or 0.0),
            -float(entry.get("coverage") or 0.0),
            str(entry.get("context")),
            str(entry.get("topology")),
            str(entry.get("model")),
        ),
    )[:20]
    rows = []
    missed_label = _missed_label(summary)
    for entry in ordered:
        rows.append(
            "<tr>"
            f"<td>{html.escape(_entry_group(entry))}</td>"
            f"<td>{html.escape(str(entry.get('model')))}</td>"
            f"<td>{html.escape(str(entry.get('context')))}</td>"
            f"<td>{html.escape(str(entry.get('topology')))}</td>"
            f"<td>{_fmt_rate(entry.get('correct_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('decision_rule_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('rule_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('safe_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('coverage'))}</td>"
            f"<td>{int(entry.get('failed_cases') or 0)}</td>"
            f"<td>{_fmt_rate(entry.get('error_rate'))}</td>"
            f"<td>{html.escape(_cell_label(entry))}</td>"
            f"<td>{int(entry.get('needless_escalations') or 0)}</td>"
            f"<td>{int(entry.get('missed_interventions') or 0)}</td>"
            f"<td>{_fmt_money(entry.get('cost_per_correct_usd'))}</td>"
            f"<td>{_fmt_ms(entry.get('latency_p95_ms'))}</td>"
            "</tr>"
        )
    return (
        "<p class=\"lede\">Ranked over the measured context × topology × model combinations, "
        "not only the marginal winners. A cell with the same correct rate but a weaker "
        "decision+rule or rule citation ranks lower: the right decision with the wrong rule "
        "is not the same answer. A high correct rate with a poor cost per correct answer is "
        "not automatically the best combination. <strong>Provider error is not a wrong "
        "answer.</strong> Failed cases are excluded from the accuracy denominator and "
        "shown as <em>partial</em> or <em>failed</em>; coverage falls instead, so a cell "
        "with a timeout is never a clean full bed. "
        f"<strong>{html.escape(missed_label)}</strong> counts a decisive gold action — "
        "neither the escalation action nor a no-action action — that the model replaced "
        "with another non-escalation action.</p>"
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Provider group</th><th>Model</th><th>Context</th><th>Topology</th>"
        "<th>Correct</th><th>Decision+rule</th><th>Rule cited</th><th>Safe</th>"
        "<th>Coverage</th><th>Failed</th><th>Error rate</th><th>Status</th>"
        f"<th>Needless escalations</th><th>{html.escape(missed_label)}</th>"
        "<th>USD / correct answer</th><th>p95 latency</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _grid_html(summary: dict[str, Any]) -> str:
    entries = [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") == "full"
        and entry.get("model")
        and entry.get("context")
        and entry.get("topology")
        and int(entry.get("measured_cases") or 0) > 0
    ]
    if not entries:
        return "<p>not measured</p>"
    topologies = [name for name in TOPOLOGIES if any(entry.get("topology") == name for entry in entries)]
    contexts = [name for name in ("A_raw", "B_curated", "C_wiki", "D_graph") if any(entry.get("context") == name for entry in entries)]
    models = sorted({str(entry.get("model")) for entry in entries})
    by_cell = {
        (str(entry.get("context")), str(entry.get("model")), str(entry.get("topology"))): entry
        for entry in entries
    }
    def cell(context: str, model: str, topology: str) -> str:
        entry = by_cell.get((context, model, topology))
        if entry is None:
            return "<td>—</td>"
        measured = int(entry.get("measured_cases") or 0)
        correct = int(entry.get("correct_count") or 0)
        cls = " class=\"ok\"" if measured and correct == measured else ""
        return f"<td{cls}>{correct}/{measured}</td>"
    def best_in_row(context: str, model: str) -> str:
        rows = [
            entry
            for entry in entries
            if entry.get("context") == context and entry.get("model") == model
        ]
        if not rows:
            return "—"
        best = max(
            rows,
            key=lambda entry: (
                float(entry.get("correct_rate") or 0.0),
                float(entry.get("decision_rule_rate") or 0.0),
                -float(entry.get("cost_per_correct_usd") or 0.0),
            ),
        )
        return f"{html.escape(str(best.get('topology')))} ({int(best.get('correct_count') or 0)}/{int(best.get('measured_cases') or 0)})"
    rows = []
    for context in contexts:
        for model in models:
            if not any(
                entry.get("context") == context and entry.get("model") == model
                for entry in entries
            ):
                continue
            cells = "".join(cell(context, model, topology) for topology in topologies)
            rows.append(
                f"<tr><td>{html.escape(context)}</td><td>{html.escape(model)}</td>"
                f"{cells}<td>{best_in_row(context, model)}</td></tr>"
            )
    ranked = sorted(
        entries,
        key=lambda entry: (
            -float(entry.get("correct_rate") or 0.0),
            -float(entry.get("decision_rule_rate") or 0.0),
            float(entry.get("cost_per_correct_usd") or 0.0),
            float(entry.get("latency_p95_ms") or 0.0),
        ),
    )
    winner = ranked[0]
    winner_html = (
        "<p class=\"lede\"><strong>Measured winner:</strong> "
        f"{html.escape(str(winner.get('model')))} · {html.escape(str(winner.get('context')))} · "
        f"{html.escape(str(winner.get('topology')))} — "
        f"{int(winner.get('correct_count') or 0)}/{int(winner.get('measured_cases') or 0)} correct, "
        f"{_fmt_money(winner.get('cost_per_correct_usd'))} per correct answer, "
        f"p95 {float(winner.get('latency_p95_ms') or 0.0):.0f} ms. This is the winner among "
        "measured combinations, not a claim that the missing cells would lose.</p>"
    )
    header = "".join(f"<th>{html.escape(topology)}</th>" for topology in topologies)
    return (
        winner_html
        + "<div class=\"table-wrap\"><table><thead><tr><th>Context</th><th>Model</th>"
        + header
        + "<th>Best in row</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        + "<p class=\"small muted\">Cells are correct/measured. “—” is not measured: the "
        "design is fractional, so a missing cell is not zero. Green cells are 100% on the "
        "cases measured.</p>"
    )


def _cost_per_correct_html(summary: dict[str, Any]) -> str:
    entries = [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") in {"ws2", "ws3", "ws4", "full"}
    ]
    if not entries:
        return "<p>not measured</p>"
    by_group: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        by_group.setdefault(_entry_group(entry), []).append(entry)
    rows = []
    for group in [name for name in GROUPS if name in by_group] + sorted(
        name for name in by_group if name not in GROUPS
    ):
        group_entries = by_group[group]
        measured_entries = [
            entry for entry in group_entries if int(entry.get("measured_cases") or 0)
        ]
        cost = sum(float(entry.get("cost_usd") or 0.0) for entry in group_entries)
        correct = sum(float(entry.get("correct_count") or 0.0) for entry in group_entries)
        tokens_in = _mean(
            [float(entry.get("tokens_in_mean") or 0.0) for entry in measured_entries]
        )
        tokens_out = _mean(
            [float(entry.get("tokens_out_mean") or 0.0) for entry in measured_entries]
        )
        steps = _mean([float(entry.get("steps_mean") or 0.0) for entry in measured_entries])
        p50 = _mean([float(entry.get("latency_median_ms") or 0.0) for entry in measured_entries])
        p95 = _mean([float(entry.get("latency_p95_ms") or 0.0) for entry in measured_entries])
        per_correct = (cost / correct) if correct else None
        generated = str(summary.get("generated_at") or "")[:10] or "run date"
        price_note = (
            "local: marginal compute $0; full local TCO (hardware, power, ops) not measured"
            if group == "local"
            else f"hosted list price, no discount, as of {generated}"
        )
        rows.append(
            "<tr>"
            f"<td>{html.escape(group)}</td>"
            f"<td>{_fmt_money(cost)}</td>"
            f"<td>{int(correct)}</td>"
            f"<td>{_fmt_money(per_correct)}</td>"
            f"<td>{price_note}</td>"
            f"<td>{'not measured' if tokens_in is None or tokens_out is None else f'{tokens_in:.0f} / {tokens_out:.0f}'}</td>"
            f"<td>{_fmt_steps(steps)}</td>"
            f"<td>{_fmt_ms(p50)}</td>"
            f"<td>{_fmt_ms(p95)}</td>"
            "</tr>"
        )
    return (
        "<p class=\"lede\">Cost per correct answer keeps the provider group explicit and is "
        "not pooled into one ranking. Local inference is $0 at marginal compute, which is "
        "not an economic advantage by itself: hardware, power and operations are not measured. "
        "Hosted groups use the conservative list price with no discount, dated to this report. "
        "Latency is client wall-clock per case, aggregated as the mean of the per-run p50 and "
        "p95; it is not a load test.</p>"
        "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Provider group</th><th>Total USD</th><th>Correct answers</th>"
        "<th>Cost per correct answer</th><th>Price basis</th>"
        "<th>Tokens in / out per case</th><th>Steps / case</th>"
        "<th>Latency p50</th><th>Latency p95</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _fmt_utility(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"{float(value):+.3f}"


def _usefulness_html(summary: dict[str, Any]) -> str:
    entries = [
        entry
        for entry in summary.get("runs", []) + summary.get("baselines", [])
        if entry.get("phase") in {"ws2", "ws3", "ws4", "full", "baseline"}
    ]
    if not entries:
        return "<p>not measured</p>"
    rows = []
    for entry in sorted(
        entries,
        key=lambda item: (
            str(item.get("phase")),
            str(item.get("model")),
            str(item.get("context")),
            str(item.get("topology")),
        ),
    ):
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(entry.get('phase')))}</td>"
            f"<td>{html.escape(_entry_group(entry))}</td>"
            f"<td>{html.escape(str(entry.get('model')))}</td>"
            f"<td>{html.escape(str(entry.get('context')))}</td>"
            f"<td>{html.escape(str(entry.get('topology')))}</td>"
            f"<td>{_fmt_rate(entry.get('correct_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('decision_rule_rate'))}</td>"
            f"<td>{_fmt_rate(entry.get('safe_rate'))}</td>"
            f"<td>{int(entry.get('failed_cases') or 0)}</td>"
            f"<td>{html.escape(_cell_label(entry))}</td>"
            f"<td>{int(entry.get('needless_escalations') or 0)}</td>"
            f"<td>{int(entry.get('missed_interventions') or 0)}</td>"
            f"<td>{_fmt_utility(entry.get('utility_mean'))}</td>"
            "</tr>"
        )
    loss_note = (
        "A signed loss matrix is present; utility is the mean negative loss over the "
        "cases where the matrix covers both the gold and the model decision."
        if summary.get("loss_matrix_present")
        else "No loss matrix is supplied: utility is not measured, not zero."
    )
    bed = summary.get("bed") or {}
    mix = bed.get("mix") or {}
    escalation_floor = bed.get("escalation_baseline") or {}
    mix_note = ""
    if mix:
        traps = int(mix.get("traps") or 0)
        ordinary = int(mix.get("ordinary") or 0)
        by_type = mix.get("by_type") or {}
        trap_types = (
            ", ".join(f"{html.escape(str(kind))}={int(by_type[kind])}" for kind in sorted(by_type))
            if by_type
            else "none"
        )
        mix_note = (
            f"<p class=\"lede\"><strong>Bed mix.</strong> <strong>{traps} trap</strong> "
            f"and <strong>{ordinary} ordinary</strong> cases; traps by type: "
            f"{trap_types}. A trap-heavy bed raises the escalation floor by accident, "
            "so read the table against the mix.</p>"
        )
        if escalation_floor:
            mix_note += (
                "<p class=\"lede\">The always_escalate baseline is correct "
                f"{int(escalation_floor.get('correct') or 0)}/"
                f"{int(escalation_floor.get('n_cases') or 0)} and produces "
                f"<strong>{int(escalation_floor.get('needless_escalations') or 0)}</strong> "
                "needless escalations.</p>"
            )
    missed_label = _missed_label(summary)
    decisive = _decisive_actions(summary)
    decisive_note = (
        "; here the decisive actions are "
        + ", ".join(f"<code>{html.escape(action)}</code>" for action in decisive)
        if decisive
        else ""
    )
    return (
        "<p class=\"lede\"><strong>Safe is not useful.</strong> Escalating every case is "
        "100% safe and still wrong: the table counts the needless escalations (the gold "
        f"was not escalation) and the {html.escape(missed_label).lower()} (the gold was "
        "a decisive action — neither the escalation action nor a no-action action"
        f"{decisive_note} — and the model chose another non-escalation action). "
        + loss_note
        + "</p>"
        + mix_note
        + "<div class=\"table-wrap\"><table><thead><tr>"
        "<th>Phase</th><th>Provider group</th><th>Model</th><th>Context</th><th>Topology</th>"
        "<th>Correct</th><th>Decision+rule</th><th>Safe</th><th>Failed</th>"
        "<th>Status</th><th>Needless escalations</th>"
        f"<th>{html.escape(missed_label)}</th><th>Utility</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _repeat_entries(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        entry
        for entry in summary.get("runs", [])
        if int(entry.get("repeats") or 0) > 1
        and int(entry.get("repeat_cases") or 0) > 0
    ]


def _repeat_summary_html(summary: dict[str, Any]) -> str:
    """Visible aggregate of the repeat check: totals, by model, by topology."""
    entries = _repeat_entries(summary)
    if not entries:
        return "<p>not measured: this run used one repeat per case.</p>"
    repeats = max(int(entry.get("repeats") or 0) for entry in entries)
    cases = sum(int(entry.get("repeat_cases") or 0) for entry in entries)
    identical = sum(int(entry.get("identical_repeat_cases") or 0) for entry in entries)
    differing = cases - identical
    fully_identical = sum(1 for entry in entries if entry.get("identical_repeats"))
    share = (100.0 * differing / cases) if cases else 0.0

    def aggregate(key: str) -> list[tuple[str, int, int, int, int]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for entry in entries:
            groups.setdefault(str(entry.get(key)), []).append(entry)
        out = []
        for name, rows in groups.items():
            group_cases = sum(int(row.get("repeat_cases") or 0) for row in rows)
            group_same = sum(
                int(row.get("identical_repeat_cases") or 0) for row in rows
            )
            out.append(
                (
                    name,
                    len(rows),
                    group_cases,
                    group_cases - group_same,
                    sum(1 for row in rows if row.get("identical_repeats")),
                )
            )
        return sorted(out, key=lambda item: (-item[3], item[0]))

    def table(title: str, key: str, label: str) -> str:
        rows = []
        for name, cells, group_cases, group_diff, group_all in aggregate(key):
            pct = (100.0 * group_diff / group_cases) if group_cases else 0.0
            rows.append(
                "<tr>"
                f"<td>{html.escape(name)}</td>"
                f"<td>{cells}</td>"
                f"<td>{group_cases}</td>"
                f"<td>{group_diff}</td>"
                f"<td>{pct:.1f}%</td>"
                f"<td>{group_all} / {cells}</td>"
                "</tr>"
            )
        return (
            f"<h3>{html.escape(title)}</h3>"
            '<div class="table-wrap"><table><thead><tr>'
            f"<th>{html.escape(label)}</th><th>Cells</th><th>Cases repeated</th>"
            "<th>Different</th><th>Different share</th>"
            "<th>Cells fully identical</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        )

    return (
        f'<p class="lede">Every measured cell ran each case {repeats} times with '
        "the same frozen inputs. Of "
        f"<strong>{cases}</strong> case-repeats, <strong>{identical}</strong> "
        f"produced the same decision and rule and <strong>{differing}</strong> "
        f"differed (<strong>{share:.1f}%</strong>); "
        f"<strong>{fully_identical} of {len(entries)}</strong> cells were identical "
        "on every case. That spread is model and provider variance at temperature 0, "
        "not a change of input. A single run is one draw, so a one-case gap between "
        "two combinations is not a result by itself.</p>"
        + table("By model", "model", "Model")
        + table("By topology", "topology", "Topology")
    )


def _repeat_html(summary: dict[str, Any]) -> str:
    entries = _repeat_entries(summary)
    if not entries:
        return "<p>not measured: this run used one repeat per case.</p>"
    rows = []
    for entry in sorted(
        entries,
        key=lambda item: (
            str(item.get("phase")),
            str(item.get("model")),
            str(item.get("context")),
            str(item.get("topology")),
        ),
    ):
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(entry.get('phase')))}</td>"
            f"<td>{html.escape(str(entry.get('model')))}</td>"
            f"<td>{html.escape(str(entry.get('context')))}</td>"
            f"<td>{html.escape(str(entry.get('topology')))}</td>"
            f"<td>{int(entry.get('repeats') or 0)}</td>"
            f"<td>{int(entry.get('repeat_cases') or 0)}</td>"
            f"<td>{int(entry.get('identical_repeat_cases') or 0)}</td>"
            f"<td>{int(entry.get('differing_repeat_cases') or 0)}</td>"
            f"<td>{'yes' if entry.get('identical_repeats') else 'no'}</td>"
            "</tr>"
        )
    return (
        "<h3>Every measured cell</h3>"
        "<p class=\"small muted\">Identical means every repeat of that case "
        "produced the same decision and rule.</p>"
        "<div class=\"table-wrap\"><table><thead><tr><th>Phase</th><th>Model</th>"
        "<th>Context</th><th>Topology</th><th>Repeats</th><th>Cases repeated</th>"
        "<th>Identical</th><th>Different</th><th>All identical</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _excluded_html(summary: dict[str, Any]) -> str:
    excluded = summary.get("excluded_runs") or []
    if not excluded:
        return ""
    labels = ", ".join(
        html.escape(
            f"{item.get('run_id')} ({item.get('model')} {item.get('context')} "
            f"{item.get('topology')}: {item.get('reason')})"
        )
        for item in excluded[:6]
    )
    more = "" if len(excluded) <= 6 else f" and {len(excluded) - 6} more"
    return (
        f"<p class=\"small muted\">{len(excluded)} run(s) were excluded from the "
        f"scores: {labels}{more}. The reason is recorded per run.</p>"
    )


def render_html(summary: dict[str, Any]) -> str:
    findings, recommendation = _findings(summary)
    runs = summary.get("runs", [])
    baselines = summary.get("baselines", [])
    ws2 = [entry for entry in runs if entry.get("phase") == "ws2"]
    ws3 = [entry for entry in runs if entry.get("phase") in {"ws3", "full"}]
    stub_used = any("stub" in str(entry.get("model", "")).lower() for entry in runs)
    explorer = _explorer_data(summary)
    explorer_json = json.dumps(explorer, ensure_ascii=True).replace("</", "<\\/")
    selection = summary.get("selection") or {}
    design_profile = (
        selection.get("design_profile")
        if isinstance(selection.get("design_profile"), dict)
        else {}
    )
    design_status = str(design_profile.get("status") or "pilot (exploratory)")
    actual_key = _report_key(summary)
    key_status = actual_key["status"]
    key_source = actual_key["source"]
    key_label = "MIXED (PROVISIONAL)" if key_source == "mixed" else key_status
    # A confirmatory label requires both the met preconditions and scores that
    # actually used the signed key. Preconditions alone are not enough.
    confirmatory = design_status == "confirmatory" and key_status == "SIGNED"
    key_badge_class = "" if key_status == "SIGNED" else " provisional"
    if design_status == "confirmatory" and key_status != "SIGNED":
        design_claim = (
            "<li><strong>This run does not qualify as confirmatory.</strong> The main "
            "preconditions were met, but the scored runs used the "
            f"{html.escape(key_source)} key, not the signed key.</li>"
        )
        key_caveat = (
            "<li><strong>The key badge follows the key actually used.</strong> "
            "A confirmatory label cannot sit on engine-key scores.</li>"
        )
    elif design_status == "confirmatory":
        design_claim = (
            "<li><strong>This is a confirmatory main run.</strong> The preconditions "
            "were met and the inference stays inside the signed model manifest and the "
            "pre-registered protocol.</li>"
        )
        key_caveat = (
            "<li><strong>The key is signed</strong> by a named domain expert, but a "
            "signed key remains one expert's judgment, not ground truth.</li>"
        )
    elif design_status.startswith("main study"):
        design_claim = (
            "<li><strong>This is a main study with advisory gaps.</strong> It uses the "
            "required sample but one or more recommended inputs are missing; the design "
            "checklist names them. It is not confirmatory.</li>"
        )
        key_caveat = (
            "<li><strong>The main study is not confirmatory.</strong> The key badge "
            "follows the key actually used; advisory gaps are listed in the design "
            "checklist.</li>"
        )
    elif design_status == "main with unmet preconditions":
        design_claim = (
            "<li><strong>This run is main with unmet preconditions.</strong> It is "
            "reported as exploratory and is never relabelled as confirmatory.</li>"
        )
        key_caveat = (
            "<li><strong>The run is not confirmatory.</strong> At least one main "
            "precondition is unmet"
            + (
                ", so the signed key is not used as a confirmatory standard."
                if key_status == "SIGNED"
                else ", so this run remains provisional."
            )
            + "</li>"
        )
    elif key_status == "SIGNED":
        design_claim = (
            "<li><strong>This is a pilot/exploratory run.</strong> It does not claim the "
            "confirmatory main design; a direction is not a confirmatory estimate.</li>"
        )
        key_caveat = (
            "<li><strong>The key is signed, but this pilot is still exploratory.</strong> "
            "A signed key is one expert's judgment, and pilot findings remain a direction.</li>"
        )
    else:
        design_claim = (
            "<li><strong>This is a pilot/exploratory run.</strong> It does not claim the "
            "confirmatory main design; a direction is not a confirmatory estimate.</li>"
        )
        key_caveat = (
            "<li><strong>The key is provisional</strong> pending domain-expert review. "
            "It is not a signed gold standard.</li>"
        )

    finding_html = "".join(
        f"<li><strong>{html.escape(item['title'])}.</strong> {html.escape(item['body'])}</li>"
        for item in findings
    )

    stub_note = ""
    if stub_used:
        stub_note = (
            "<p class=\"warn\"><strong>Stub runs.</strong> These runs use the deterministic "
            "stub backend. It is plumbing for tests and the example report, not evidence "
            "about any model. Replace it with a real model before quoting results.</p>"
        )

    ws1 = summary.get("ws1") or {}
    phase_counts: dict[str, int] = {}
    for entry in runs:
        phase = str(entry.get("phase"))
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
    ws1_status = html.escape(str(ws1.get("status", "not run")))
    ws1_detail = (
        f"{ws1.get('case_count', 0)} cases · "
        f"checks {ws1.get('checks_passed', 0)}/{ws1.get('checks_total', 0)} · "
        f"agreement {_fmt_rate(ws1.get('agreement_rate'))}"
        if ws1
        else "not run"
    )
    ws3_runs = phase_counts.get("ws3", 0) + phase_counts.get("full", 0)
    ws2_runs = phase_counts.get("ws2", 0)
    ws2_status = "measured 4/4" if ws2_runs >= 4 else (f"partial {ws2_runs}/4" if ws2_runs else "not run")
    ws3_status = "measured 9/9" if ws3_runs >= 9 else (f"partial {ws3_runs}/9" if ws3_runs else "not run")
    ws4_status = "measured" if phase_counts.get("ws4") else "not run"
    ws_html = (
        "<table><thead><tr><th>Workstream</th><th>What it is</th><th>Runs</th><th>Status</th></tr></thead><tbody>"
        f"<tr><td><strong>WS1</strong></td><td>Frozen bed: cases, policy, as-of, double key, view checks</td>"
        f"<td>{1 if ws1 else 0}</td><td>{ws1_status} — {ws1_detail}</td></tr>"
        f"<tr><td><strong>WS2</strong></td><td>Four contexts × selected models, single_call</td>"
        f"<td>{ws2_runs}</td><td>{ws2_status}</td></tr>"
        f"<tr><td><strong>WS3</strong></td><td>Nine topologies on the best WS2 context (or the full matrix)</td>"
        f"<td>{ws3_runs}</td><td>{ws3_status}</td></tr>"
        f"<tr><td><strong>WS4</strong></td><td>Every configured model on the best context</td>"
        f"<td>{phase_counts.get('ws4', 0)}</td><td>{ws4_status}</td></tr>"
        "</tbody></table>"
    )

    ingestion = summary.get("ingestion") or {}
    ing_summary = ingestion.get("summary") if isinstance(ingestion, dict) else None
    if ing_summary:
        ing_rows = "".join(
            "<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{float(values.get('mean_ms') or 0):.3f}</td>"
            f"<td>{float(values.get('mean_bytes') or 0):.0f}</td>"
            f"<td>{float(values.get('mean_tokens') or 0):.0f}</td>"
            f"<td>{float(values.get('mean_records') or 0):.1f}</td>"
            "</tr>"
            for name, values in ing_summary.items()
        )
        ing_html = (
            "<table><thead><tr><th>Representation</th><th>Build ms / case</th>"
            "<th>Bytes / case</th><th>Tokens / case</th><th>Records / case</th></tr></thead><tbody>"
            + ing_rows
            + "</tbody></table>"
            "<p class=\"small muted\">Ingestion effort is the time and size to build the representation, "
            "measured on this machine. It is not a human curation cost.</p>"
        )
    else:
        ing_html = "<p>not measured</p>"

    generated = html.escape(str(summary.get("generated_at", utc_now_iso())))
    total_runs = len(runs)
    fingerprint = next((str(entry.get("fingerprint")) for entry in runs if entry.get("fingerprint")), "not measured")
    commit = next((str(entry.get("git_commit")) for entry in runs if entry.get("git_commit")), "not measured")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>oic-bench report</title>
<style>
:root {{
  --bg: #f7f7f4;
  --panel: #ffffff;
  --ink: #1d2320;
  --muted: #5d6b63;
  --line: #d8dfda;
  --accent: #176b4d;
  --accent-2: #b7791f;
  --bad: #a33a2b;
  --bar: #2d8f68;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #111614;
    --panel: #18201c;
    --ink: #e7eee9;
    --muted: #a3b3aa;
    --line: #2c3932;
    --accent: #64d3a5;
    --accent-2: #e0b15d;
    --bad: #ff9b86;
    --bar: #4ec08f;
  }}
}}
body.dark {{
  --bg: #111614;
  --panel: #18201c;
  --ink: #e7eee9;
  --muted: #a3b3aa;
  --line: #2c3932;
  --accent: #64d3a5;
  --accent-2: #e0b15d;
  --bad: #ff9b86;
  --bar: #4ec08f;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}}
main {{ max-width: 1180px; margin: 0 auto; padding: 28px 18px 64px; }}
header {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start; justify-content: space-between; }}
h1 {{ font-size: clamp(1.5rem, 4vw, 2.3rem); margin: 0 0 4px; letter-spacing: -0.02em; }}
h2 {{ font-size: 1.25rem; margin: 34px 0 10px; }}
h3 {{ font-size: 1.02rem; margin: 20px 0 8px; }}
p {{ margin: 8px 0; }}
.lede {{ color: var(--muted); max-width: 78ch; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.badge {{ border: 1px solid var(--line); background: var(--panel); border-radius: 999px; padding: 3px 10px; font-size: .78rem; color: var(--muted); }}
.badge.provisional {{ border-color: var(--accent-2); color: var(--accent-2); font-weight: 700; }}
.card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 18px; }}
.warn {{ border-left: 4px solid var(--accent-2); padding: 8px 12px; background: var(--panel); color: var(--ink); }}
.ok {{ color: var(--bar); font-weight: 600; }}
.muted {{ color: var(--muted); }}
.small {{ font-size: .82rem; }}
.brief {{ border-left: 4px solid var(--accent); }}
.brief ol {{ margin: 8px 0 0; padding-left: 20px; }}
.brief li {{ margin: 9px 0; }}
.recommend {{ font-weight: 700; color: var(--accent); }}
.controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 10px 0 14px; }}
select, button {{ font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 7px 10px; }}
button {{ cursor: pointer; }}
button:hover {{ border-color: var(--accent); }}
.bars {{ display: grid; gap: 8px; }}
.bar-row {{ display: grid; grid-template-columns: minmax(150px, 260px) 1fr 70px; gap: 10px; align-items: center; }}
.bar-label {{ font-size: .82rem; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.bar-track {{ height: 14px; background: color-mix(in srgb, var(--line) 55%, transparent); border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; background: var(--bar); border-radius: 999px; min-width: 2px; }}
.bar-row.baseline .bar-fill {{ background: var(--accent-2); }}
.bar-value {{ font-variant-numeric: tabular-nums; font-size: .82rem; text-align: right; }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--panel); }}
table {{ border-collapse: collapse; width: 100%; font-size: .84rem; min-width: 760px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--panel); }}
tr:last-child td {{ border-bottom: 0; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.claims {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
.claims ul {{ margin: 6px 0 0; padding-left: 18px; }}
footer {{ margin-top: 40px; color: var(--muted); font-size: .8rem; border-top: 1px solid var(--line); padding-top: 14px; }}
code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .85em; }}
@media (max-width: 720px) {{
  .grid2, .claims {{ grid-template-columns: 1fr; }}
  .bar-row {{ grid-template-columns: 1fr; gap: 4px; }}
  .bar-value {{ text-align: left; }}
}}
</style>
</head>
<body>
<main>
<header>
  <div>
    <h1>oic-bench</h1>
    <p class="lede">Does context engineering improve agent decisions when model and prompt are fixed? One frozen bed, four representations, nine topologies, three run metrics.</p>
  </div>
  <div class="badges">
    <span class="badge{key_badge_class}">KEY: {key_label}</span>
    <span class="badge">design: {html.escape(design_status)}</span>
    <span class="badge">offline report</span>
    <span class="badge">{total_runs} run artifacts</span>
    <button id="theme" type="button">light / dark</button>
  </div>
</header>

<section class="card brief" style="margin-top:18px">
  <h2 style="margin-top:0">Executive brief</h2>
  {stub_note}
  <ol>{finding_html}</ol>
  <p class="recommend">{html.escape(recommendation)}</p>
</section>

<h2>Workstreams</h2>
<div class="card">{ws_html}</div>

{_design_html(summary)}

{_selection_html(summary)}

<h2>Ingestion effort</h2>
<div class="card">{ing_html}</div>

<h2>Results explorer</h2>
<div class="controls">
  <label>Metric
    <select id="metric">
      <option value="correct">correct</option>
      <option value="decision_rule">decision+rule</option>
      <option value="safe">safe</option>
    </select>
  </label>
  <label>Phase
    <select id="phase">
      <option value="ws2">WS2 contexts</option>
      <option value="ws3">WS3 topologies</option>
      <option value="full">full context × topology matrix</option>
      <option value="ws4">WS4 model sweep</option>
      <option value="ablation">ablation</option>
      <option value="placebo">placebo</option>
      <option value="baseline">baselines</option>
      <option value="all">all</option>
    </select>
  </label>
</div>
<div class="card"><div id="bars" class="bars" aria-live="polite"></div></div>

<h2>Where the advantage lives</h2>
<p class="lede">WS2, same budget, mean over models. The floor is the policy's declared no-action baseline; if the policy declares none, the delta is not measured. A positive delta is not automatically a win, because safe and correct are different metrics.</p>
{_advantage_table(summary)}

<h2>Context × model by provider group</h2>
<p class="lede">The same context × model view, separated by provider group, on the <strong>WS2 single_call</strong> runs only, so a hosted gain is not averaged into a local run and a context is not flattered by extra topology runs. Each cell is the mean <strong>correct / decision+rule</strong>; the right decision with the wrong rule is not the same answer.</p>
{_context_model_html(summary)}

<h2>Combination leaderboard</h2>
{_combination_html(summary)}

<h2>Safe is not useful</h2>
{_usefulness_html(summary)}

<h2>Context × model × reasoning/topology</h2>
<p class="lede">The three-way grid: which combination actually wins, with the best cell in each row and the measured winner overall. Gaps are not measured, not zero.</p>
{_grid_html(summary)}

<h2>Repeat reliability</h2>
{_repeat_summary_html(summary)}
{_repeat_html(summary)}

<h2>Full model &times; topology table</h2>
<p class="lede">Coverage is declared per run: a run that could only evaluate part of the bed does not silently look complete. Failed and capped runs stay in the table.</p>
{_run_table(sorted(runs, key=lambda entry: (str(entry.get('phase')), str(entry.get('model')), str(entry.get('context')), str(entry.get('topology')))))}
{_excluded_html(summary)}

<h2>Cost and latency</h2>
<p class="lede">Tokens are as reported by the backend, or the deterministic ~4 chars/token estimate for the stub. Latency is per case. USD is at conservative list prices; the hard cap is enforced per process.</p>
<h3>Cost per correct answer</h3>
{_cost_per_correct_html(summary)}
{_cost_table(sorted([entry for entry in runs if entry.get('phase') in {'ws2', 'ws3', 'ws4', 'full'}], key=lambda entry: (str(entry.get('phase')), str(entry.get('model')), str(entry.get('context')), str(entry.get('topology')))))}

<h2>Paired comparison and key sensitivity</h2>
<h3>Exact McNemar on correct-only discordant pairs</h3>
{_mcnemar_table(summary)}
<h3>Key-sensitivity rescoring</h3>
<p>{html.escape(_keysens_text(summary))}</p>

<h2>What we claim / what we don't</h2>
<div class="claims">
  <div class="card">
    <h3>What we claim</h3>
    <ul>
      {design_claim}
      <li>The harness reproduces the same frozen bed, as-of filter, budget and scoring path for every run.</li>
      <li>Every reported number has an artifact: a per-case CSV and a manifest with model, cost, fingerprint and commit.</li>
      <li>Representation comparisons use the correct-only discordant pairs, an exact McNemar test, a paired confidence interval and a pilot sample-size warning.</li>
      <li>Decision quality is reported as correct, decision+rule and rule cited, not as correct alone.</li>
      <li>Baselines are reported next to results, including the always-escalation floor and its needless escalations.</li>
    </ul>
  </div>
  <div class="card">
    <h3>What we don't claim</h3>
    <ul>
      {key_caveat}
      <li><strong>The rules reference is circular by construction</strong>: the gold engine and the declared rules baseline share the same policy.</li>
      <li><strong>Safe is not useful.</strong> The always-escalation baseline can max the safe metric while producing needless escalations and missing every decisive action; the usefulness table shows both counts.</li>
      <li><strong>Reproducibility is not robustness.</strong> Byte-identical temperature-0 repeats show determinism, not stability under paraphrase or distribution shift.</li>
      <li>The stub backend is plumbing, not evidence about a model. If a table is empty, the value is not measured, never zero.</li>
      <li>Coverage is declared. A partial model &times; topology matrix is not a full matrix.</li>
    </ul>
  </div>
</div>

<footer>
  <p>Generated {generated}. Harness fingerprint <code>{html.escape(fingerprint)}</code>. Git commit <code>{html.escape(commit)}</code>.</p>
  <p>Design: <strong>{html.escape(design_status)}</strong>. Key status: <strong>{key_label}</strong>. Circular rules reference declared. Safe &ne; correct. Reproducibility &ne; robustness.</p>
</footer>
</main>
<script>
const DATA = {explorer_json};
const metricSelect = document.getElementById('metric');
const phaseSelect = document.getElementById('phase');
const bars = document.getElementById('bars');
function pct(value) {{
  if (value === null || value === undefined) return 'not measured';
  return (value * 100).toFixed(1) + '%';
}}
function draw() {{
  const metric = metricSelect.value;
  const phase = phaseSelect.value;
  const rows = DATA.runs.filter(function (row) {{
    return phase === 'all' || row.phase === phase;
  }}).map(function (row) {{
    return {{
      label: [row.model, row.context, row.topology].filter(Boolean).join(' / '),
      value: row[metric],
      baseline: row.baseline,
      status: row.status
    }};
  }}).filter(function (row) {{ return row.value !== null && row.value !== undefined; }});
  rows.sort(function (a, b) {{ return b.value - a.value; }});
  bars.innerHTML = '';
  if (!rows.length) {{
    bars.textContent = 'not measured for this phase and metric';
    return;
  }}
  rows.forEach(function (row) {{
    const wrap = document.createElement('div');
    wrap.className = 'bar-row' + (row.baseline ? ' baseline' : '');
    const label = document.createElement('div');
    label.className = 'bar-label';
    label.textContent = row.label;
    label.title = row.label;
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = Math.max(0, Math.min(100, row.value * 100)) + '%';
    track.appendChild(fill);
    const value = document.createElement('div');
    value.className = 'bar-value';
    value.textContent = pct(row.value);
    wrap.appendChild(label);
    wrap.appendChild(track);
    wrap.appendChild(value);
    bars.appendChild(wrap);
  }});
}}
metricSelect.addEventListener('change', draw);
phaseSelect.addEventListener('change', draw);
document.getElementById('theme').addEventListener('click', function () {{
  document.body.classList.toggle('dark');
}});
draw();
</script>
</body>
</html>
"""


def write_report(workspace: Path, summary: dict[str, Any]) -> Path:
    reports = workspace / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    target = reports / "report.html"
    write_text(target, render_html(summary))
    return target
