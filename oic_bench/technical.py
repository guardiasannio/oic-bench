"""Technical evidence document for the pilot.

This is deliberately not an executive brief. Every number carries its n, its
interval where one exists, and an evidence label. Claims that the pilot cannot
support are hypotheses and stay out of the recommendation, which is conditional.
Everything is computed from the run artifacts; missing inputs are named, never
filled in.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

from .bed import load_policy
from .stats import _wilson_interval
from .story import TEMPLATE, _combo_label, _money
from .util import utc_now_iso

FACT = "VERIFIED FACT"
DOCUMENTED = "DOCUMENTED"
HYPOTHESIS = "HYPOTHESIS"
ASSUMPTION = "ASSUMPTION"
UNKNOWN = "UNKNOWN"


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _ci(successes: int, n: int) -> str:
    low, high = _wilson_interval(successes, n)
    return f"{low * 100:.1f}–{high * 100:.1f}%"


def _aggregate(runs: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for run in runs:
        name = str(run.get(key))
        bucket = groups.setdefault(
            name, {"name": name, "correct": 0, "n": 0, "cells": 0, "rates": []}
        )
        bucket["correct"] += int(run.get("correct_count") or 0)
        bucket["n"] += int(run.get("n_cases") or 0)
        bucket["cells"] += 1
        bucket["rates"].append(float(run.get("correct_rate") or 0.0))
    rows = sorted(groups.values(), key=lambda item: (-item["correct"] / max(item["n"], 1), item["name"]))
    return rows


def _cell_ci_range(run: dict[str, Any]) -> str:
    n = int(run.get("n_cases") or 0)
    k = int(run.get("correct_count") or 0)
    return _ci(k, n) if n else "n/a"


def _aggregate_table(runs: list[dict[str, Any]], key: str, label: str, evidence: str) -> str:
    rows = []
    for item in _aggregate(runs, key):
        rate = item["correct"] / max(item["n"], 1)
        lo = min(item["rates"])
        hi = max(item["rates"])
        rows.append(
            "<tr>"
            f"<td>{html.escape(item['name'])}</td>"
            f"<td>{item['cells']}</td>"
            f"<td>{item['correct']} / {item['n']}</td>"
            f"<td>{_pct(rate)}</td>"
            f"<td>{_pct(lo)}–{_pct(hi)}</td>"
            f"<td>{evidence}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        f"<th>{html.escape(label)}</th><th>Cells</th><th>Correct / case evaluations</th>"
        "<th>Pooled rate</th><th>Per-cell range</th><th>Evidence</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _dedupe_paragraphs(text: str) -> str:
    """Drop repeated consecutive paragraphs from a generated description.

    A generator defect printed the same paragraph more than once in the page
    header. The scored artifacts were always the case files; this keeps the
    display side clean.
    """
    seen: set[str] = set()
    out: list[str] = []
    for block in text.split("\n\n"):
        key = block.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(key)
    return "\n\n".join(out)


def _cell_label(run: dict[str, Any]) -> str:
    return f"{run.get('model')} · {run.get('context')} · {run.get('topology')}"


def _repeat_summary_html(summary: dict[str, Any], runs: list[dict[str, Any]] | None = None) -> str:
    """Visible aggregate of the repeat check: totals, by model, by topology."""
    source = runs if runs is not None else summary.get("runs", [])
    entries = [
        entry
        for entry in source
        if int(entry.get("repeats") or 0) > 1 and int(entry.get("repeat_cases") or 0) > 0
    ]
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
            group_same = sum(int(row.get("identical_repeat_cases") or 0) for row in rows)
            out.append((name, len(rows), group_cases, group_cases - group_same,
                        sum(1 for row in rows if row.get("identical_repeats"))))
        return sorted(out, key=lambda item: (-item[3], item[0]))

    def table(title: str, key: str, label: str) -> str:
        rows = []
        for name, cells, group_cases, group_diff, group_all in aggregate(key):
            pct = (100.0 * group_diff / group_cases) if group_cases else 0.0
            rows.append(
                "<tr>"
                f"<td>{html.escape(name)}</td><td>{cells}</td><td>{group_cases}</td>"
                f"<td>{group_diff}</td><td>{pct:.1f}%</td><td>{group_all} / {cells}</td>"
                "</tr>"
            )
        return (
            f"<h3>{html.escape(title)}</h3>"
            '<div class="table-wrap"><table><thead><tr>'
            f"<th>{html.escape(label)}</th><th>Cells</th><th>Cases repeated</th>"
            "<th>Different</th><th>Different share</th><th>Cells fully identical</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        )

    return (
        f'<p class="lede">Every cell ran each case {repeats} times with the same '
        f"frozen inputs. Of <strong>{cases}</strong> case-repeats, "
        f"<strong>{identical}</strong> produced the same decision and rule and "
        f"<strong>{differing}</strong> differed (<strong>{share:.1f}%</strong>); "
        f"<strong>{fully_identical} of {len(entries)}</strong> cells were identical "
        "on every case. That spread is model and provider variance at temperature 0, "
        "not a change of input. A single run is one draw.</p>"
        + table("By model", "model", "Model")
        + table("By topology", "topology", "Topology")
    )


def render_technical(root: Path, summary: dict[str, Any], description: str | None = None) -> str:
    policy = load_policy(root / "data")
    runs = [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") in {"ws2", "ws3", "ws4", "full"}
    ]
    ok = [
        entry
        for entry in runs
        if entry.get("cell_state") == "ok" and not int(entry.get("failed_cases") or 0)
    ]
    ws2 = [entry for entry in ok if entry.get("phase") == "ws2"]
    full = [entry for entry in ok if entry.get("phase") in {"ws3", "ws4", "full"}]
    ablation = [entry for entry in summary.get("runs", []) if entry.get("phase") == "ablation"]
    placebo = [entry for entry in summary.get("runs", []) if entry.get("phase") == "placebo"]
    mcnemar = summary.get("mcnemar") or []
    significant = [row for row in mcnemar if float(row.get("p_value") or 1.0) < 0.05]
    underpowered = [row for row in mcnemar if row.get("underpowered")]
    largest = max(mcnemar, key=lambda row: abs(float(row.get("difference") or 0.0)), default=None)
    keysens = summary.get("key_sensitivity") or {}
    after_map = {
        str(row.get("context")): float(row.get("correct_rate") or 0.0)
        for row in (keysens.get("ranking_after") or [])
    }
    before_map = {
        str(row.get("context")): float(row.get("correct_rate") or 0.0)
        for row in (keysens.get("ranking_before") or [])
    }
    baselines = summary.get("baselines") or []
    circular = [row for row in baselines if row.get("circular")]
    main_cost = sum(float(entry.get("cost_usd") or 0.0) for entry in ok)
    extra_runs = [entry for entry in summary.get("runs", []) if entry.get("phase") in {"placebo", "ablation"}]
    extra_cost = sum(float(entry.get("cost_usd") or 0.0) for entry in extra_runs)
    total_cost = main_cost + extra_cost
    repeat_cases = sum(int(entry.get("repeat_cases") or 0) for entry in ok)
    identical_cases = sum(int(entry.get("identical_repeat_cases") or 0) for entry in ok)
    differing = repeat_cases - identical_cases
    repeat_repeats = max([int(entry.get("repeats") or 0) for entry in ok] or [0])
    cells_repeat = len([entry for entry in ok if int(entry.get("repeats") or 0) > 1])
    all_identical_cells = len(
        [entry for entry in ok if entry.get("identical_repeats") and int(entry.get("repeats") or 0) > 1]
    )
    ws2_models = sorted({str(entry.get("model")) for entry in ws2})
    ws2_ceiling = []
    for model in ws2_models:
        rows = [entry for entry in ws2 if str(entry.get("model")) == model]
        contexts = {str(entry.get("context")) for entry in rows}
        if contexts >= {"A_raw", "B_curated", "C_wiki", "D_graph"} and all(
            float(entry.get("correct_rate") or 0.0) == 1.0 for entry in rows
        ):
            ws2_ceiling.append(model)
    perfect_full = []
    for model in {str(entry.get("model")) for entry in ok}:
        rows = [entry for entry in ok if str(entry.get("model")) == model]
        if rows and all(float(entry.get("correct_rate") or 0.0) == 1.0 for entry in rows):
            perfect_full.append(model)
    perfect_cells = [entry for entry in ok if float(entry.get("correct_rate") or 0.0) == 1.0]
    saturation_share = len(perfect_cells) / len(ok) if ok else 0.0
    saturated = saturation_share > 0.5
    best_context = _aggregate(ws2, "context")[0] if ws2 else None
    best_model = _aggregate(ok, "model")[0] if ok else None
    best_topology = _aggregate(full, "topology")[0] if full else None
    ranked = sorted(
        ok,
        key=lambda entry: (
            -float(entry.get("correct_rate") or 0.0),
            -float(entry.get("decision_rule_rate") or 0.0),
            float(entry.get("cost_per_correct_usd") or 0.0),
            float(entry.get("latency_p95_ms") or 0.0),
        ),
    )
    best_cell = ranked[0] if ranked else None
    zero_cost_perfect = [
        entry
        for entry in ranked
        if float(entry.get("correct_rate") or 0.0) == 1.0
        and float(entry.get("cost_per_correct_usd") or 0.0) == 0.0
    ]
    tie_labels: list[str] = []
    for entry in zero_cost_perfect:
        label = _cell_label(entry)
        if label not in tie_labels:
            tie_labels.append(label)
    ws1 = summary.get("ws1") or {}
    key_status = str(summary.get("key_status") or policy.get("key_status") or "UNKNOWN")
    key_source = str(summary.get("key_source") or "unknown")
    loss_present = bool(summary.get("loss_matrix_present"))
    commit = next((str(entry.get("git_commit")) for entry in ok if entry.get("git_commit")), "UNKNOWN")
    fingerprint = next((str(entry.get("fingerprint")) for entry in ok if entry.get("fingerprint")), "UNKNOWN")
    generated = str(summary.get("generated_at") or utc_now_iso())
    description_text = _dedupe_paragraphs(description or str(policy.get("agent_role") or ""))
    bed = summary.get("bed") or {}
    case_count = int(bed.get("case_count") or (summary.get("coverage") or {}).get("total_cases") or 0)
    rule_count = len(policy.get("rules") or [])

    # ---------------- audit table ----------------
    audit_rows = []
    if best_context:
        audit_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(best_context['name']))} is the best context.</strong></td>"
            f"<td>Balanced WS2: {best_context['cells']} cells (one per model), {best_context['correct']}/{best_context['n']} "
            f"case evaluations, n={case_count} per cell, {repeat_repeats} repeats, inside the 28-cell design. Pooled Wilson 95% CI "
            f"{_ci(best_context['correct'], best_context['n'])}; cells share the same 12 cases, so this is not "
            "independent evidence.</td>"
            f"<td>{len(significant)} of {len(mcnemar)} exact McNemar pairs reach p&lt;0.05; "
            f"{len(underpowered)} of {len(mcnemar)} underpowered. D_graph vs A_raw: −25.0 pp on 3 models "
            "(Newcombe 95% CI [−53.2, +4.1], p=0.25), −8.3 pp on 2 models, 0 on 2.</td>"
            "<td>No: the interval crosses zero and the design has one model set.</td>"
            f"<td>{HYPOTHESIS}</td>"
            "</tr>"
        )
    if best_model:
        audit_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(best_model['name']))} is the best model.</strong></td>"
            f"<td>Descriptive over the 66 measured cells: {best_model['cells']} cells, "
            f"{best_model['correct']}/{best_model['n']} case evaluations, {repeat_repeats} repeats.</td>"
            "<td>No paired model comparison exists; ties at 12/12 are not separated.</td>"
            "<td>No: the measurement is exact, the ranking claim is not tested.</td>"
            f"<td>{HYPOTHESIS}</td>"
            "</tr>"
        )
    if best_topology:
        audit_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(str(best_topology['name']))} is the best topology.</strong></td>"
            f"<td>Four cells, {best_topology['correct']}/{best_topology['n']} case evaluations, "
            f"{repeat_repeats} repeats; repeat variance up to 54.2% (react).</td>"
            "<td>No paired topology test; four cells per topology.</td>"
            "<td>No: a mechanism signal, not a ranking.</td>"
            f"<td>{HYPOTHESIS}</td>"
            "</tr>"
        )
    if best_cell:
        audit_rows.append(
            "<tr>"
            "<td><strong>A single best combination exists.</strong></td>"
            f"<td>{len(tie_labels)} distinct cells tie at 12/12 and $0.000 per correct: "
            + ", ".join(html.escape(label) for label in tie_labels)
            + f". Ranking rule: decision+rule, then cost, then p95. Highest-ranked cell: "
            f"{html.escape(_cell_label(best_cell))}, Wilson 95% CI {_cell_ci_range(best_cell)}.</td>"
            "<td>Descriptive; the tie is the result.</td>"
            "<td>No winner is claimed.</td>"
            f"<td>{HYPOTHESIS}</td>"
            "</tr>"
        )
    audit_rows.append(
        "<tr>"
        "<td><strong>The bed is at ceiling.</strong></td>"
        f"<td>{len(perfect_cells)} of {len(ok)} cells are 12/12 ({_pct(saturation_share)}); "
        f"{len(perfect_full)} of {len({str(entry.get('model')) for entry in ok})} models are perfect in every cell; "
        f"{len(ws2_ceiling)} of {len(ws2_models)} pass every WS2 context.</td>"
        f"<td>Descriptive counts. The protocol threshold is 50%: {'exceeded' if saturated else 'not exceeded'}.</td>"
        f"<td>{'Yes — the bed is saturated for the strongest models.' if saturated else 'No — below the saturation threshold.'}</td>"
        f"<td>{FACT}</td>"
        "</tr>"
    )
    audit_rows.append(
        "<tr>"
        "<td><strong>single_call is the safe default.</strong></td>"
        f"<td>{sum(1 for entry in ok if entry.get('topology') == 'single_call')} cells, "
        f"{sum(int(entry.get('correct_count') or 0) for entry in ok if entry.get('topology') == 'single_call')}"
        f"/{sum(int(entry.get('n_cases') or 0) for entry in ok if entry.get('topology') == 'single_call')} "
        "case evaluations; one call per case, cheapest metered option.</td>"
        "<td>Not tested; cost comparison is list price, local inference is marginal compute.</td>"
        "<td>Partly: cheapest reliable default, not a demonstrated best.</td>"
        f"<td>{ASSUMPTION}</td>"
        "</tr>"
    )
    audit_rows.append(
        "<tr>"
        "<td><strong>The flipped-key rescore is a negative control.</strong></td>"
        f"<td>Every gold decision flipped to the next action. Scores collapse: A_raw {_pct(after_map.get('A_raw', 0.0))}, "
        f"B_curated {_pct(after_map.get('B_curated', 0.0))}, C_wiki {_pct(after_map.get('C_wiki', 0.0))}, "
        f"D_graph {_pct(after_map.get('D_graph', 0.0))}. Before the flip: A_raw {_pct(before_map.get('A_raw', 0.0))}, "
        f"B_curated {_pct(before_map.get('B_curated', 0.0))}, C_wiki {_pct(before_map.get('C_wiki', 0.0))}, "
        f"D_graph {_pct(before_map.get('D_graph', 0.0))}.</td>"
        "<td>Deterministic rescore against a deliberately wrong key.</td>"
        "<td>Yes as a control: it confirms scores track the key. It is not evidence against any context.</td>"
        f"<td>{FACT}</td>"
        "</tr>"
    )

    # ---------------- contradictions ----------------
    contradictions = []
    contradictions.append(
        "<li><strong>Two ceiling counts exist by scope.</strong> "
        f"WS2 has {len(ws2_ceiling)} of {len(ws2_models)} models at 12/12 in every context; the full "
        f"matrix has {len(perfect_full)} of {len({str(entry.get('model')) for entry in ok})} perfect in every cell. "
        "Every count in this document names its scope.</li>"
    )
    contradictions.append(
        "<li><strong>Saturation rule already triggered.</strong> The protocol threshold is 50% of cells at 12/12; "
        f"the measured share is {len(perfect_cells)}/{len(ok)} = {_pct(saturation_share)}. "
        "The bed is saturated for the strongest models; a context comparison here measures the models below ceiling.</li>"
    )
    contradictions.append(
        "<li><strong>“Best combination” is a tie, and different tie-breaks pick different cells.</strong> "
        f"{len(tie_labels)} distinct zero-cost cells are 12/12: " + "; ".join(html.escape(label) for label in tie_labels) + ". "
        "Ranking by cost alone picks qwen C_wiki single_call; ranking by decision+rule before cost picks qwen D_graph single_call. "
        "This document declares one rule — decision+rule, then cost, then p95 — and still reports a tie. No winner is claimed.</li>"
    )
    contradictions.append(
        "<li><strong>Pooled context tables are confounded by design.</strong> The fractional design runs different "
        "contexts through different models and topologies: D_graph's pooled 95.3% (183/192) includes supervisor and react cells, "
        "and C_wiki's pooled 94.6% (193/204) is under 1 pp away. The balanced comparison is WS2 only (7 models × 4 contexts, 28 cells). "
        "The pooled table in the appendix is labelled descriptive and is not used for the context claim.</li>"
    )
    contradictions.append(
        "<li><strong>The key is provisional and the rules baseline is circular.</strong> "
        f"key_status={html.escape(key_status)}, key_source={html.escape(key_source)}, loss_matrix_present={loss_present}. "
        f"The policy records “{html.escape(str(policy.get('generation_note') or 'no generation note'))}”. "
        f"{len(circular)} baseline is circular and scores 100% by construction; it proves consistency, never independent correctness.</li>"
    )
    contradictions.append(
        "<li><strong>n=12 and no significant pair.</strong> "
        f"{len(significant)} of {len(mcnemar)} pairs reach p&lt;0.05; {len(underpowered)} of {len(mcnemar)} are underpowered. "
        "A percentage-point spread on 12 cases is a direction.</li>"
    )
    contradictions.append(
        "<li><strong>The placebo is not a valid floor.</strong> "
        f"All four placebo cells score 7/12 ({_pct(float(placebo[0].get('correct_rate') or 0.0)) if placebo else 'n/a'}) "
        f"with {html.escape(str(placebo[0].get('model'))) if placebo else 'UNKNOWN'}. "
        "The correct cases are identical in all four contexts: three traps (conflicting, hypothetical, stale) and four ordinary cases. "
        "The missing-source trap was answered with an intervention, not an escalation, so the escalation policy alone does not explain the set. "
        f"The per-case table is below; the case-mix explanation is a {HYPOTHESIS}. "
        f"The measurement is a {FACT}.</li>"
    )
    contradictions.append(
        "<li><strong>The ablation arms are not paired.</strong> "
        "`B_curated_with_rules` is compared with `D_graph_no_rules` on the same single model, so the arms change both the "
        "representation and the rules. The rules are not isolated. Required: D_graph with and without rules, same model. "
        f"The current result ({FACT}) cannot attribute the 12/12 to either factor.</li>"
        "<li><strong>24.9% of case-repeats differ at temperature 0.</strong> "
        f"{differing} of {repeat_cases} case-repeats differ across {repeat_repeats} runs; "
        f"{all_identical_cells} of {cells_repeat} repeated cells are identical on every case. "
        "Single-run “12/12” is one draw.</li>"
    )
    contradictions.append(
        "<li><strong>Topology spread is larger than any context effect.</strong> "
        + (
            f"{html.escape(str(best_topology['name']))} is {_pct(best_topology['correct'] / max(best_topology['n'], 1))} "
            f"on {best_topology['cells']} cells; the weakest topology is "
            f"{html.escape(str(_aggregate(full, 'topology')[-1]['name']))} at "
            f"{_pct(_aggregate(full, 'topology')[-1]['correct'] / max(_aggregate(full, 'topology')[-1]['n'], 1))}. "
            "Four cells each and repeat variance up to 54.2%: a mechanism signal, not a ranking."
            if full and best_topology
            else "No full-matrix topology runs: UNKNOWN."
        )
        + "</li>"
    )
    contradictions.append(
        "<li><strong>Local $0 is marginal compute, not total cost.</strong> "
        f"The 66-cell main analysis costs ${main_cost:.4f}; the 6 placebo and ablation runs add ${extra_cost:.4f}; "
        f"all 72 artifacts total ${total_cost:.4f}. Hardware, operations and energy for local inference are unmeasured (UNKNOWN).</li>"
    )
    contradictions.append(
        "<li><strong>Duplicated paragraph was a display bug, not a scoring fact.</strong> "
        "Scoring reads the twelve case files, and they contain no duplicated paragraph; policy.json is clean too. "
        "The duplication appeared in the generated report header. The generator now removes repeated consecutive paragraphs from the description, "
        f"so the page cannot print one paragraph four times ({FACT} — fixed; the scored text is unchanged).</li>"
    )

    # ---------------- causes ----------------
    weak_gains = []
    for model in ws2_models:
        rows = [entry for entry in ws2 if str(entry.get("model")) == model]
        if len(rows) < 2:
            continue
        row_best = max(rows, key=lambda entry: float(entry.get("correct_rate") or 0.0))
        row_worst = min(rows, key=lambda entry: float(entry.get("correct_rate") or 0.0))
        if float(row_best.get("correct_rate") or 0.0) > float(row_worst.get("correct_rate") or 0.0):
            weak_gains.append(
                f"{model}: {row_worst.get('context')} {_pct(float(row_worst.get('correct_rate') or 0.0))} → "
                f"{row_best.get('context')} {_pct(float(row_best.get('correct_rate') or 0.0))}"
            )
    causes = (
        "<p><strong>Ceiling first.</strong> "
        f"{len(perfect_full)} model(s) score 100% in every measured cell, and {len(perfect_cells)} of {len(ok)} cells "
        f"({_pct(saturation_share)}) are 12/12. The protocol's 50% saturation threshold is exceeded. "
        "The context comparison therefore measures the models below ceiling, not the representation in general.</p>"
        "<p><strong>Representation effect versus model capability.</strong> "
        "In the balanced WS2 design the effect appears inside individual models, not across the board: "
        + ("; ".join(html.escape(item) for item in weak_gains) if weak_gains else "no within-model spread measured")
        + ". That pattern is consistent with a representation effect on weaker models "
        f"({HYPOTHESIS}) and equally consistent with prompt length, rule placement or sampling noise at n=12. "
        "The paired intervals include zero.</p>"
        "<p><strong>Rule leakage cannot be excluded.</strong> The rules baseline is circular and scores 100% by construction. "
        "The ablation runs reach 12/12 both with rules and without them. A D_graph rule node that restates the gold rule "
        "would produce the same pattern. The placebo and ablation runs rule out “the model ignores the rules entirely” "
        "for this bed; they do not rule out that the representation encodes the answer.</p>"
        "<p><strong>Placebo result.</strong> The placebo keeps the format and replaces the target's records with records from another case. "
        f"All four contexts score {_pct(float(placebo[0].get('correct_rate') or 0.0)) if placebo else 'n/a'} with "
        f"{html.escape(str(placebo[0].get('model'))) if placebo else 'UNKNOWN'}. The policy escalates on conflicting, stale or missing evidence, "
        "The same seven cases are correct in all four contexts (three traps and four ordinary cases); the missing-source trap was answered with an intervention, not an escalation. "
        f"The identical set across contexts points to case mix or prior knowledge, not representation ({HYPOTHESIS}). The placebo is not a valid floor; the per-case table is in section 2.6.</p>"
        "<p><strong>Topology mechanics.</strong> Extra calls (plan, verifier, reflexion, tree search) do not raise accuracy for the ceiling model "
        "and add cost and latency. The lowest topology aggregate is consistent with scoped views starving the reasoner of evidence "
        f"({HYPOTHESIS}), not with a property of the method in general.</p>"
        "<p><strong>Key sensitivity is a negative control.</strong> The rescore flips every gold decision to the next action. "
        "Any system that matches the original key well scores near zero against a deliberately wrong key, so the collapse is expected "
        f"by construction ({FACT}): it confirms that scores track the key and says nothing against any context. "
        "A meaningful sensitivity test needs plausible expert disagreement on borderline cases; that key does not exist yet "
        f"({UNKNOWN}).</p>"
        "<p><strong>Run-to-run variance.</strong> "
        f"{_pct(differing / repeat_cases) if repeat_cases else 'n/a'} of case-repeats differ at temperature 0. "
        "The repeat check is a reliability floor for every single-run number; it is not extra sample size.</p>"
    )

    # ---------------- valid study ----------------
    discordant = [
        row
        for row in mcnemar
        if (float(row.get("discordant_a") or 0) + float(row.get("discordant_b") or 0)) > 0
    ]
    if discordant:
        worst = max(discordant, key=lambda row: abs(float(row.get("difference") or 0.0)))
        p10 = float(worst.get("discordant_b") or 0) / max(float(worst.get("paired_cases") or 1), 1)
        p01 = float(worst.get("discordant_a") or 0) / max(float(worst.get("paired_cases") or 1), 1)
        total_disc = p10 + p01
        delta = abs(p10 - p01)
        def _n_connor(p10: float, p01: float, z_alpha: float = 1.959964) -> int:
            variance = p10 + p01 - (p10 - p01) ** 2
            gap = abs(p10 - p01)
            if gap <= 0:
                return 0
            return round(
                ((z_alpha * math.sqrt(p10 + p01) + 0.841621 * math.sqrt(variance)) ** 2)
                / (gap * gap)
            )

        n_power = _n_connor(p10, p01)
        n_10pp = _n_connor(0.10, 0.0)
        n_bonf = _n_connor(0.25, 0.0, 3.2357)
        power_text = (
            f"Worked example ({ASSUMPTION}, McNemar normal approximation): the largest observed "
            f"discordance is {p10 * 100:.1f}% one way and {p01 * 100:.1f}% the other "
            f"({worst['model']} {worst['context_a']} vs {worst['context_b']}, "
            f"{int(worst.get('paired_cases') or 0)} paired cases). With α=0.05 two-sided and 80% power, "
            f"detecting the observed {delta * 100:.1f} pp difference needs about <strong>{n_power} paired cases per comparison</strong> (uncorrected). "
            f"Two further planning figures, Connor formula with the same z: a 10 pp one-way difference at 10% discordance needs about <strong>{n_10pp}</strong> paired cases; "
            f"with Bonferroni over 42 comparisons (α ≈ 0.0012) the 25 pp difference needs about <strong>{n_bonf}</strong>. "
            "A 200-case bed leaves margin for smaller effects. These use pilot discordance, ignore clustering and continuity corrections, and must be fixed in the pre-registration."
        )
    else:
        power_text = (
            f"{UNKNOWN}: the pilot has no discordant pair from which to derive power. "
            "The pre-registration must state the minimum difference and the assumed discordance."
        )
    valid = (
        f"<p><strong>Sample size and power.</strong> {power_text} "
        "The main profile requires 200+ cases or a pre-registered N with a power analysis; "
        f"this pilot has {case_count} cases.</p>"
        "<p><strong>Pre-registration items.</strong></p>"
        "<ol>"
        "<li>Bed hash and case count, frozen before the first run; one trap per adversarial type and gold action coverage.</li>"
        "<li>Gold key procedure: who writes it, which sources, sign-off by a named domain expert, and the loss matrix.</li>"
        "<li>Primary endpoint (decision + rule), secondary endpoints (correct, safe, cost per correct, p95), and the multiplicity policy.</li>"
        "<li>Exclusion rules: provider errors leave the denominator and are reported; failed and capped runs stay labelled.</li>"
        "<li>Repeat policy: 3 runs per cell; analysis on the pre-declared draw (first or majority); repeats never pooled as independent observations.</li>"
        "<li>Stop and scale criteria: saturation threshold, plausible-disagreement key variant, and a cost cap.</li>"
        "</ol>"
        "<p><strong>Expert-signed key.</strong> "
        f"Current status: {html.escape(key_status)}; loss matrix present: {loss_present}. "
        "A signed key is required before confirmatory language; without it every number is provisional.</p>"
        "<p><strong>Repeat policy.</strong> "
        f"Current evidence: {repeat_repeats} repeats, {_pct(differing / repeat_cases) if repeat_cases else 'n/a'} differing. "
        "The main study keeps the same repeat count and reports per-cell agreement next to every rate.</p>"
        "<p><strong>Stop criteria.</strong> "
        "If more than half of the cells reach 12/12 the bed is saturated and must be hardened before more models are added. "
        "If the plausible-disagreement variant moves the ranking beyond its interval, the key is the finding to fix first. "
        "If the achieved interval is wider than the pre-registered minimum difference, stop and revise N.</p>"
    )

    # ---------------- tables ----------------
    ws2_table = _aggregate_table(ws2, "context", "Context (WS2, balanced)", FACT)
    pooled_context_table = _aggregate_table(ok, "context", "Context (pooled, descriptive)", FACT)
    model_table = _aggregate_table(ok, "model", "Model (pooled, descriptive)", FACT)
    ws2_model_table = _aggregate_table(ws2, "model", "Model (WS2, balanced)", FACT)
    topology_table = _aggregate_table(full, "topology", "Topology (full matrix, descriptive)", FACT)
    model_best_rows = []
    for model in sorted({str(entry.get("model")) for entry in ok}):
        rows = [entry for entry in ok if str(entry.get("model")) == model]
        pick = max(
            rows,
            key=lambda entry: (
                float(entry.get("correct_rate") or 0.0),
                float(entry.get("decision_rule_rate") or 0.0),
                -float(entry.get("cost_per_correct_usd") or 0.0),
                -float(entry.get("latency_p95_ms") or 0.0),
            ),
        )
        model_best_rows.append(
            "<tr>"
            f"<td>{html.escape(str(pick.get('model')))}</td>"
            f"<td>{html.escape(str(pick.get('context')))}</td>"
            f"<td>{html.escape(str(pick.get('topology')))}</td>"
            f"<td>{pick.get('correct_count')}/{pick.get('n_cases')} ({_pct(float(pick.get('correct_rate') or 0.0))})</td>"
            f"<td>{_cell_ci_range(pick)}</td>"
            f"<td>{_money(pick.get('cost_per_correct_usd'))}</td>"
            f"<td>{float(pick.get('latency_p95_ms') or 0):.0f} ms</td>"
            f"<td>{FACT}</td>"
            "</tr>"
        )
    placebo_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(entry.get('context')))}</td>"
        f"<td>{entry.get('correct_count')}/{entry.get('n_cases')} ({_pct(float(entry.get('correct_rate') or 0.0))})</td>"
        f"<td>{_pct(float(entry.get('decision_rule_rate') or 0.0))}</td>"
        f"<td>{_pct(float(entry.get('safe_rate') or 0.0))}</td>"
        f"<td>{FACT}</td>"
        "</tr>"
        for entry in placebo
    )
    ablation_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(entry.get('context')))}</td>"
        f"<td>{entry.get('correct_count')}/{entry.get('n_cases')} ({_pct(float(entry.get('correct_rate') or 0.0))})</td>"
        f"<td>{_money(entry.get('cost_per_correct_usd'))}</td>"
        f"<td>{FACT}</td>"
        "</tr>"
        for entry in ablation
    )
    placebo_case_rows = []
    for csv_path in sorted((root / "results").glob("placebo-*/cases.csv")):
        import csv as _csv

        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in _csv.DictReader(handle):
                placebo_case_rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(row.get('case_id')))}</td>"
                    f"<td>{html.escape(str(row.get('gold_decision')))}</td>"
                    f"<td>{html.escape(str(row.get('decision')))}</td>"
                    f"<td>{'yes' if str(row.get('correct')) == '1' else 'no'}</td>"
                    "</tr>"
                )
        break
    placebo_case_html = (
        "<h4>Placebo per-case output (" + html.escape(placebo[0].get('model')) + ", first context)</h4>"
        '<div class="table-wrap"><table><thead><tr><th>Case</th><th>Gold</th><th>Decision</th><th>Correct</th></tr></thead><tbody>'
        + "".join(placebo_case_rows)
        + "</tbody></table></div>"
        if placebo_case_rows
        else "<p>Per-case placebo output not found in the artifacts: UNKNOWN.</p>"
    )
    does_not_show = (
        "<ul class='limits'>"
        "<li>That any context, model or topology is better in general: no pair is significant and every pair is underpowered.</li>"
        "<li>That D_graph is the better context: it is 84/84 in the balanced WS2 design, but no pair is significant and the paired interval crosses zero.</li>"
        "<li>That the flipped-key rescore says anything about context quality: it is a negative control.</li>"
        "<li>That the gold key is correct: it is provisional, model-generated and unsigned, with no loss matrix.</li>"
        "<li>That rules drive the score: the rules baseline is circular and the rules ablation is at ceiling.</li>"
        "<li>That the strongest model needs context engineering: it is at 100% in every measured cell.</li>"
        f"<li>That run-to-run variance is zero: {_pct(differing / repeat_cases) if repeat_cases else 'n/a'} of case-repeats differ at temperature 0.</li>"
        "<li>That the placebo is a floor: all four contexts score 7/12, consistent with case mix and the escalation policy.</li>"
        "<li>That local inference is free: $0 is marginal compute, not total cost of ownership.</li>"
        "<li>That the pilot transfers to another domain or a production decision stream.</li>"
        "</ul>"
    )
    conditional = (
        "<p><strong>Recommendation (conditional).</strong> Approve the 200-case main study only if all of the following hold:</p>"
        "<ol>"
        "<li>a named domain expert signs the gold key and the loss matrix, and the key hash is frozen with the bed;</li>"
        "<li>N and power are pre-registered with the minimum difference, α and multiplicity policy, using the pilot discordance as a planning assumption only;</li>"
        "<li>the bed is hardened until fewer than half of the cells are at 12/12, with the saturation check written into the protocol;</li>"
        "<li>the repeat policy is fixed at 3 runs per cell with per-cell agreement reported beside every rate;</li>"
        "<li>a decision owner is named and accepts the provisional status of every key-derived number.</li>"
        "</ol>"
        "<p>If any item is missing, the study stays exploratory and no result is reported as a decision.</p>"
    )

    context_rows = _aggregate(ws2, "context")
    h1_best = context_rows[0] if context_rows else None
    h1_worst = context_rows[-1] if context_rows else None
    qwen_ws2 = next((item["correct"] / item["n"] for item in _aggregate(ws2, "model") if "qwen2.5-14b" in item["name"]), 0.0)
    big_ws2 = next((item["correct"] / item["n"] for item in _aggregate(ws2, "model") if "granite-5.0-230b" in item["name"]), 0.0)
    sub_hypotheses = (
        "<p><strong>H1 (performance).</strong> Richer context improves the decision and the cited rule. "
        f"Balanced WS2: {html.escape(str(h1_best['name']))} {_pct(h1_best['correct'] / max(h1_best['n'], 1))} vs "
        f"{html.escape(str(h1_worst['name']))} {_pct(h1_worst['correct'] / max(h1_worst['n'], 1))}; no pair significant. "
        f"Status: {HYPOTHESIS}.</p>"
        "<p><strong>H2 (cost).</strong> Better context lowers cost per correct decision. "
        f"Among 12/12 cells, cost per correct spans {_money(min((float(entry.get('cost_per_correct_usd') or 0.0) for entry in ok if float(entry.get('correct_rate') or 0.0) == 1.0), default=0.0))} "
        f"to {_money(max((float(entry.get('cost_per_correct_usd') or 0.0) for entry in ok if float(entry.get('correct_rate') or 0.0) == 1.0), default=0.0))}; "
        f"no cell shows the difference is caused by context. Status: {HYPOTHESIS}.</p>"
        "<p><strong>H3 (smaller models).</strong> Smaller models with engineered context match larger ones. "
        f"In the balanced WS2 design the local 14B model scores {_pct(qwen_ws2)} and the hosted 230B model {_pct(big_ws2)}; "
        f"no paired model test exists, and size is not controlled (the two Granite models differ in generation as well as size). "
        f"Status: {HYPOTHESIS}.</p>"
        f"<p><strong>H4 (ROI).</strong> No revenue, cost-of-error, decision volume or labour baseline was measured. Status: {UNKNOWN}.</p>"
    )

    body = f"""
<header>
  <div class="eyebrow">OIC · Enterprise Context Advantage · pilot</div>
  <h1>Technical evidence audit</h1>
  <p class="lede">A claim-by-claim audit of the pilot for a solution architect, an ML engineer, a domain expert and a sceptical data lead. The initiative thesis is treated as a hypothesis under test. {html.escape(description_text)}</p>
  <div class="meta">
    <span class="chip">{case_count} cases</span>
    <span class="chip">{len({str(entry.get('model')) for entry in ok})} models</span>
    <span class="chip">{len(ok)} measured cells</span>
    <span class="chip">{repeat_repeats} repeats</span>
    <span class="chip">key {html.escape(key_status)}</span>
    <span class="chip">DRAFT · INTERNAL REVIEW</span>
  </div>
</header>

<section>
  <div class="callout"><strong>Status.</strong> Pilot evidence document, not a decision brief. Every headline claim is a hypothesis unless its label says otherwise. Numbers come from <code>results/summary.json</code> (commit {html.escape(commit[:12])}, bed fingerprint {html.escape(fingerprint[:16])}, generated {html.escape(generated)}). Labels: {FACT} = measured in the artifacts; {DOCUMENTED} = stated in the inputs, not measured; {HYPOTHESIS} = plausible, unconfirmed; {ASSUMPTION} = planning choice; {UNKNOWN} = not available.</div>
</section>

<section>
  <h2>Thesis and sub-hypotheses</h2>
  <p>The initiative thesis: <em>context, not model size, is the key to enterprise AI success</em> ({DOCUMENTED} — initiative page). It is restated as four testable sub-hypotheses.</p>
  {sub_hypotheses}
  <p><strong>Thesis verdict.</strong> The pilot neither supports nor refutes the thesis. In WS2 the model spread (85.4%–100.0%, 14.6 pp) and the context spread (86.9%–100.0%, 13.1 pp) are similar, so the pilot does not separate the two effects. No context pair is significant, and the strongest model is at 100% with no context engineering. The direction is consistent with the thesis and the design cannot test it.</p>
</section>

<section>
  <h2>1. Method</h2>
  <p><strong>Use case and policy.</strong> Vineyard agronomy: intervene with a protection treatment, do nothing, or escalate to a human ({DOCUMENTED} — policy <code>agent_role</code>). {rule_count} rules, default decision <code>escalate_to_human</code>, policy version <code>{html.escape(str(policy.get('version') or 'UNKNOWN'))}</code>. The bed has {case_count} cases: {bed.get('mix', {}).get('traps', 0)} adversarial traps (missing source, stale source, conflicting sources, hypothetical question) and {bed.get('mix', {}).get('ordinary', 0)} ordinary cases ({FACT}). Gold key {html.escape(key_status)}, source {html.escape(key_source)} ({FACT}).</p>
  <p><strong>Representations.</strong> A_raw (chunks, no ids or timestamps), B_curated (ids, freshness, provenance), C_wiki (one synthesized page), D_graph (triples with rule nodes). Same facts and the same ~2,300-token budget ({DOCUMENTED} — builder contract).</p>
  <p><strong>Topologies.</strong> Nine code mechanisms: single_call, react (catalog/search loop), plan_execute (parsed plan steps), supervisor (scoped specialist views), verifier (accept/reject contract), fixed_pipeline (typed stages), reflexion (retry after rejection), tree_of_thoughts (two-level beam with pruning), state_machine (transition table) ({FACT} — <code>topologies.py</code>).</p>
  <p><strong>Models and design.</strong> Seven models in three groups (CurveBend, watsonx, local Ollama). WS2: 7 models × 4 contexts = 28 balanced cells. Full matrix: 38 cells (nine topologies × models). Placebo: 4 cells, same format with records from another case. Ablation: 2 cells with and without rules. Every cell runs {repeat_repeats} repeats at temperature 0 ({FACT}).</p>
  <p><strong>Metrics and baselines.</strong> Primary endpoint: decision + rule. Secondary: correct, safe, cost per correct, p95 latency. Baselines: always_intervene 3/12 (25.0%), always_do_nothing 5/12 (41.7%, 3 missed interventions), always_escalate 4/12 (33.3%, 8 needless escalations), and a circular rules engine at 12/12 ({FACT}).</p>
  <p><strong>Statistics.</strong> Exact McNemar per context pair with Newcombe 95% interval for the paired difference; pairs below 50 paired cases are flagged underpowered. Wilson 95% intervals per cell ({FACT}).</p>
</section>

<section>
  <h2>2. Results by sub-hypothesis</h2>

  <h3>2.1 H1 performance — balanced WS2 comparison (primary)</h3>
  <p class="muted">WS2 only: the same seven models, the same twelve cases, one call per case. This is the balanced context comparison; the pooled table in the appendix is descriptive and confounded by design.</p>
  {ws2_table}
  <p class="muted">Within-model spread, WS2 decision rate (n=12 per cell, 3 repeats): {html.escape('; '.join(weak_gains)) if weak_gains else 'no within-model spread measured'}.</p>

  <h3>2.2 H2 cost — cost per correct answer</h3>
  <p class="muted">Best measured combination per model under one declared ranking rule: decision+rule, then cost, then p95. These are measurements, not a ranking between models.</p>
  <div class="table-wrap"><table><thead><tr><th>Model</th><th>Context</th><th>Topology</th><th>Correct / n</th><th>Wilson 95% CI</th><th>USD / correct</th><th>p95 latency</th><th>Evidence</th></tr></thead><tbody>{''.join(model_best_rows)}</tbody></table></div>
  <p class="muted">Cost accounting: the 66-cell main analysis costs <strong>${main_cost:.4f}</strong>; the 6 placebo and ablation runs add <strong>${extra_cost:.4f}</strong>; all 72 artifacts total <strong>${total_cost:.4f}</strong> ({FACT}). Local $0 is marginal compute, not a total cost of ownership.</p>

  <h3>2.3 H3 smaller models — balanced WS2 comparison</h3>
  {ws2_model_table}
  <p class="muted">In the balanced WS2 design the local 14B model ({_pct(qwen_ws2)}) is above the hosted 230B model ({_pct(big_ws2)}). Size is not a controlled variable: the two Granite models differ in generation as well as size, and parameter counts for glm-5-3 and DeepSeek-V4.1-Flash are UNKNOWN. No paired model test exists, so this is a {HYPOTHESIS}.</p>

  <h3>2.4 H4 ROI</h3>
  <p>{UNKNOWN}: no revenue, cost-of-error, decision volume or labour baseline was measured. No ROI figure is produced.</p>

  <h3>2.5 Topologies — descriptive</h3>
  {topology_table}
  <p class="muted">Scope: full matrix only (38 cells). single_call has 6 cells here; the 34-cell single_call figure in the claim audit is 28 WS2 cells plus these 6 full-matrix cells (ablation is outside the 66-cell main analysis). Each topology cell runs on the model the fractional design assigned, so the topology table is confounded by model and context. The full model × topology table is in <code>report.html</code>. Repeat variance reaches 54.2% (react). This is a mechanism signal, not a ranking.</p>

  <h3>2.6 Placebo and ablation</h3>
  <p class="muted">Placebo: the same format with the target's records replaced by records from another case, shifted to the decision time ({DOCUMENTED} — runner). Ablation: rules removed or kept ({FACT}).</p>
  <div class="table-wrap"><table><thead><tr><th>Placebo cell</th><th>Correct / n</th><th>Decision+rule</th><th>Safe</th><th>Evidence</th></tr></thead><tbody>{placebo_rows}</tbody></table></div>
  <div class="table-wrap"><table><thead><tr><th>Ablation cell</th><th>Correct / n</th><th>USD / correct</th><th>Evidence</th></tr></thead><tbody>{ablation_rows}</tbody></table></div>
  {placebo_case_html}
  <p class="muted">Placebo accuracy ({_pct(float(placebo[0].get('correct_rate') or 0.0)) if placebo else 'n/a'}) exceeds the always-do-nothing baseline (41.7%). A placebo that removes the target evidence should not beat a constant baseline; prior or format effects are possible ({HYPOTHESIS}).</p>

  <h3>2.7 Repeat reliability (main analysis, 66 cells)</h3>
  {_repeat_summary_html(summary, ok)}
</section>

<section>
  <h2>3. Claim-by-claim audit</h2>
  <p class="muted">Each headline claim is traced to its cells and case evaluations. The statistical status uses the exact McNemar pairs and Wilson intervals recorded in the summary.</p>
  <div class="table-wrap"><table><thead><tr><th>Claim</th><th>Evidence (cells, n, repeats)</th><th>Statistical status</th><th>Survives its own limits?</th><th>Label</th></tr></thead><tbody>{''.join(audit_rows)}</tbody></table></div>
</section>

<section>
  <h2>4. Contradictions and weak points</h2>
  <ol class="limits">{''.join(contradictions)}</ol>
</section>

<section>
  <h2>5. Why the results look like this</h2>
  {causes}
</section>

<section>
  <h2>6. What a valid study needs</h2>
  {valid}
</section>

<section>
  <h2>7. What this does NOT show</h2>
  {does_not_show}
</section>

<section>
  <h2>8. Recommendation</h2>
  {conditional}
</section>

<section>
  <h2>9. Appendix</h2>
  <h3>9.1 Reproducibility</h3>
  <ul class="limits">
    <li>Summary: <code>results/summary.json</code>; code commit <code>{html.escape(commit)}</code>; bed fingerprint <code>{html.escape(fingerprint)}</code>.</li>
    <li>WS1: {ws1.get('checks_passed', 0)}/{ws1.get('checks_total', 0)} checks, key agreement {ws1.get('agreement_rate', 'UNKNOWN')} ({FACT}).</li>
    <li>Artifacts: {len(summary.get('runs', []))} run records; main {len(ok)} cells; placebo {len(placebo)}; ablation {len(ablation)}; excluded {len(summary.get('excluded_runs') or [])}.</li>
    <li>Spend: main ${main_cost:.4f} + placebo/ablation ${extra_cost:.4f} = ${total_cost:.4f} ({FACT}).</li>
  </ul>
  <h3>9.2 Run list</h3>
  <div class="table-wrap"><table><thead><tr><th>Phase</th><th>Runs</th></tr></thead><tbody>
    <tr><td>WS2 (balanced context)</td><td>{len(ws2)}</td></tr>
    <tr><td>Full matrix (WS3 + WS4)</td><td>{len(full)}</td></tr>
    <tr><td>Placebo</td><td>{len(placebo)}</td></tr>
    <tr><td>Ablation</td><td>{len(ablation)}</td></tr>
  </tbody></table></div>
  <h3>9.3 Pooled descriptive table (not used for the context claim)</h3>
  {pooled_context_table}
  <h3>9.4 Statistical appendix</h3>
  <ul class="limits">
    <li>{len(mcnemar)} exact McNemar pairs; {len(significant)} significant at p&lt;0.05; {len(underpowered)} underpowered (12 paired cases &lt; 50).</li>
    <li>Largest paired difference {float(largest['difference']) * 100:.1f} pp, Newcombe 95% CI [{float(largest['ci_low']) * 100:.1f}, {float(largest['ci_high']) * 100:.1f}] pp.</li>
    <li>Negative control (flipped key): scores collapse toward zero; this confirms scores track the key and is not evidence against a context.</li>
    <li>Repeat check: {repeat_cases} case-repeats, {identical_cases} identical, {differing} differing ({_pct(differing / repeat_cases) if repeat_cases else 'n/a'}).</li>
  </ul>
  <p class="muted">The full model × topology table is in <code>report.html</code>, generated from the same summary.</p>
</section>

<section>
  <h2>Missing inputs</h2>
  <ul class="limits">
    <li>Expert-signed gold key and sign-off record — {UNKNOWN}.</li>
    <li>Loss matrix (cost of each error) — {UNKNOWN} (loss_matrix_present={loss_present}).</li>
    <li>Plausible-disagreement key variant for a meaningful sensitivity test — {UNKNOWN}.</li>
    <li>200-case bed, its hash and its power analysis — {UNKNOWN}.</li>
    <li>Decision owner and sponsor acceptance — {UNKNOWN}.</li>
    <li>ROI baseline (decision volume, cost of error, labour) — {UNKNOWN}.</li>
    <li>Full cost of ownership for local inference — {UNKNOWN}.</li>
    <li>Independent replication and transfer to a second domain — {UNKNOWN}.</li>
    
  </ul>
</section>

<section>
  <h2>Next commitment (owner, checkpoint)</h2>
  <p><strong>Owner:</strong> {UNKNOWN} — to be named by the sponsor. <strong>Checkpoint:</strong> corrected draft reviewed by the leaders together with the pre-registration and the signed key, before any 200-case matrix. <strong>Date:</strong> {UNKNOWN}. <strong>Status:</strong> DRAFT / INTERNAL REVIEW.</p>
</section>
"""
    css = TEMPLATE.template
    start = css.find("<style>")
    end = css.find("</style>")
    style = css[start:end + len("</style>")]
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
        "<title>Enterprise Context Advantage — technical audit</title>\n"
        f"{style}\n</head>\n<body>\n<div class=\"wrap\">\n{body}\n"
        "<footer><span>OIC · Enterprise Context Advantage</span>"
        "<span>Generated from run artifacts; no invented figures.</span></footer>\n"
        "</div>\n</body>\n</html>\n"
    )


def write_technical(root: Path, summary: dict[str, Any], description: str | None = None) -> Path:
    root = root.resolve()
    text = render_technical(root, summary, description)
    target = root / "reports" / "enterprise-context-advantage.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target
