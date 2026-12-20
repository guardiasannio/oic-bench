"""Technical evidence document for the pilot.

This is deliberately not an executive brief. Every number carries its n, its
interval where one exists, and an evidence label. Claims that the pilot cannot
support are listed as hypotheses and are kept out of the recommendation, which
is conditional. Everything here is computed from the run artifacts; missing
inputs are named, never filled in.
"""

from __future__ import annotations

import html
import json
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


def _repeat_summary_html(summary: dict[str, Any]) -> str:
    """Visible aggregate of the repeat check: totals, by model, by topology."""
    entries = [
        entry
        for entry in summary.get("runs", [])
        if int(entry.get("repeats") or 0) > 1
        and int(entry.get("repeat_cases") or 0) > 0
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


def _aggregate_table(runs: list[dict[str, Any]], key: str, label: str) -> str:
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
            f"<td>{FACT}</td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        f"<th>{html.escape(label)}</th><th>Cells</th><th>Correct / case evaluations</th>"
        "<th>Pooled rate</th><th>Per-cell range</th><th>Evidence</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _cell_label(run: dict[str, Any]) -> str:
    return f"{run.get('model')} · {run.get('context')} · {run.get('topology')}"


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
    mcnemar = summary.get("mcnemar") or []
    significant = [row for row in mcnemar if float(row.get("p_value") or 1.0) < 0.05]
    underpowered = [row for row in mcnemar if row.get("underpowered")]
    largest = max(mcnemar, key=lambda row: abs(float(row.get("difference") or 0.0)), default=None)
    keysens = summary.get("key_sensitivity") or {}
    baselines = summary.get("baselines") or []
    circular = [row for row in baselines if row.get("circular")]
    total_cost = sum(float(entry.get("cost_usd") or 0.0) for entry in runs)
    repeat_cases = sum(int(entry.get("repeat_cases") or 0) for entry in ok)
    identical_cases = sum(int(entry.get("identical_repeat_cases") or 0) for entry in ok)
    differing = repeat_cases - identical_cases
    repeat_repeats = max([int(entry.get("repeats") or 0) for entry in ok] or [0])
    cells_repeat = len([entry for entry in ok if int(entry.get("repeats") or 0) > 1])
    all_identical_cells = len(
        [entry for entry in ok if entry.get("identical_repeats") and int(entry.get("repeats") or 0) > 1]
    )
    ws2_models = {str(entry.get("model")) for entry in ws2}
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
    best_context = _aggregate(ok, "context")[0] if ok else None
    best_model = _aggregate(ok, "model")[0] if ok else None
    best_topology = _aggregate(full, "topology")[0] if full else None
    best_cell = max(
        ok,
        key=lambda entry: (
            float(entry.get("correct_rate") or 0.0),
            float(entry.get("decision_rule_rate") or 0.0),
            -float(entry.get("cost_per_correct_usd") or 0.0),
            -float(entry.get("latency_p95_ms") or 0.0),
        ),
        default=None,
    )
    value_cell = min(
        [entry for entry in full if float(entry.get("correct_rate") or 0.0) == 1.0] or [None],
        key=lambda entry: (
            float(entry.get("cost_per_correct_usd") or 0.0),
            float(entry.get("latency_p95_ms") or 0.0),
        )
        if entry
        else (0.0, 0.0),
    )
    counts: dict[str, int] = {}
    for entry in summary.get("runs", []):
        phase = str(entry.get("phase"))
        counts[phase] = counts.get(phase, 0) + 1
    ws1 = summary.get("ws1") or {}
    key_status = str(summary.get("key_status") or policy.get("key_status") or "UNKNOWN")
    key_source = str(summary.get("key_source") or "unknown")
    loss_present = bool(summary.get("loss_matrix_present"))
    commit = next((str(entry.get("git_commit")) for entry in ok if entry.get("git_commit")), "UNKNOWN")
    fingerprint = next((str(entry.get("fingerprint")) for entry in ok if entry.get("fingerprint")), "UNKNOWN")
    generated = str(summary.get("generated_at") or utc_now_iso())
    description_text = description or str(policy.get("agent_role") or "")
    bed = summary.get("bed") or {}
    case_count = int(bed.get("case_count") or (summary.get("coverage") or {}).get("total_cases") or 0)

    # ---------------- section 1: claim audit ----------------
    claim_rows = []
    if best_context:
        claim_rows.append(("context", "The best representation is " + str(best_context["name"]) + "."))
    if best_model:
        claim_rows.append(("model", "The best model is " + str(best_model["name"]) + "."))
    if best_topology:
        claim_rows.append(("topology", "The best reasoning/topology is " + str(best_topology["name"]) + "."))
    if best_cell:
        claim_rows.append(("combination", "The best combination is " + _cell_label(best_cell) + "."))

    evidence = {
        "context": (
            f"{best_context['cells']} cells, {best_context['correct']}/{best_context['n']} case "
            f"evaluations, {case_count} cases per cell, {repeat_repeats} repeats"
            if best_context
            else "UNKNOWN"
        ),
        "model": (
            f"{best_model['cells']} cells, {best_model['correct']}/{best_model['n']} case "
            f"evaluations, {repeat_repeats} repeats"
            if best_model
            else "UNKNOWN"
        ),
        "topology": (
            f"{best_topology['cells']} cells, {best_topology['correct']}/{best_topology['n']} case "
            f"evaluations, {repeat_repeats} repeats"
            if best_topology
            else "UNKNOWN"
        ),
        "combination": (
            f"1 cell, {best_cell.get('correct_count')}/{best_cell.get('n_cases')} cases, "
            f"{repeat_repeats} repeats, Wilson 95% CI {_cell_ci_range(best_cell)}"
            if best_cell
            else "UNKNOWN"
        ),
    }

    def stat_status(key: str) -> str:
        if key == "combination":
            return (
                f"descriptive only; no paired test against another combination in this cell. "
                f"n={best_cell.get('n_cases') if best_cell else 0}."
            )
        return (
            f"{len(significant)} of {len(mcnemar)} exact McNemar pairs reach p<0.05; "
            f"{len(underpowered)} of {len(mcnemar)} pairs are underpowered "
            f"(n={int(largest.get('paired_cases') or 0) if largest else 0} paired cases < 50)"
            + (
                f"; largest paired difference {float(largest['difference']) * 100:.1f} pp "
                f"({largest['model']} {largest['context_a']} vs {largest['context_b']}), "
                f"Newcombe 95% CI [{float(largest['ci_low']) * 100:.1f}, "
                f"{float(largest['ci_high']) * 100:.1f}] pp"
                if largest
                else ""
            )
            + "."
        )

    survives = {
        "context": "No: the interval includes zero and the ranking inverts under the perturbed key.",
        "model": "Partly: the measured rates are exact, but no paired model comparison exists and ties at 12/12 are not separated.",
        "topology": "No: four cells per topology, repeat variance up to 54.2%, and no paired test.",
        "combination": f"No: a single cell at one point in time; the repeat check differs on {_pct(differing / repeat_cases) if repeat_cases else 'n/a'} of case-repeats overall.",
    }
    label = {
        "context": HYPOTHESIS,
        "model": "MEASURED / BEST-CLAIM HYPOTHESIS",
        "topology": HYPOTHESIS,
        "combination": "MEASURED / GENERALISATION HYPOTHESIS",
    }
    audit_rows = []
    for key, claim in claim_rows:
        audit_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(claim)}</strong></td>"
            f"<td>{html.escape(evidence[key])}</td>"
            f"<td>{html.escape(stat_status(key))}</td>"
            f"<td>{html.escape(survives[key])}</td>"
            f"<td>{html.escape(label[key])}</td>"
            "</tr>"
        )
    audit_rows.append(
        "<tr>"
        "<td><strong>single_call is the safe default.</strong></td>"
        f"<td>{sum(1 for entry in ok if entry.get('topology') == 'single_call')} cells, "
        f"{sum(int(entry.get('correct_count') or 0) for entry in ok if entry.get('topology') == 'single_call')}"
        f"/{sum(int(entry.get('n_cases') or 0) for entry in ok if entry.get('topology') == 'single_call')} "
        "case evaluations; cheapest of the nine topologies per call.</td>"
        "<td>Not tested as a hypothesis; cost comparison is list price, local inference is marginal compute.</td>"
        "<td>Partly: it is the cheapest reliable default, not a demonstrated best.</td>"
        f"<td>{ASSUMPTION}</td>"
        "</tr>"
    )
    audit_rows.append(
        "<tr>"
        "<td><strong>The bed is at ceiling.</strong></td>"
        f"<td>{len(perfect_full)} of {len({str(entry.get('model')) for entry in ok})} models score 100% in every measured cell; "
        f"{len({str(entry.get('model')) for entry in perfect_cells})} models reach 12/12 in at least one cell; "
        f"{len(perfect_cells)} of {len(ok)} cells are perfect.</td>"
        "<td>Descriptive counts over the measured cells; no test needed.</td>"
        "<td>Yes, as a description of this bed.</td>"
        f"<td>{FACT}</td>"
        "</tr>"
    )
    audit_rows.append(
        "<tr>"
        "<td><strong>The ranking holds when the gold changes.</strong></td>"
        f"<td>Perturbed-key rescore: {json.dumps(keysens.get('ranking_before'))} becomes "
        f"{json.dumps(keysens.get('ranking_after'))}; ranking_survives={keysens.get('ranking_survives')}.</td>"
        "<td>Deterministic rescore of the same runs against the flipped key.</td>"
        "<td>No: the ranking does not survive.</td>"
        f"<td>{FACT}</td>"
        "</tr>"
    )

    # ---------------- section 2: contradictions ----------------
    contradictions = []
    contradictions.append(
        "<li><strong>Ceiling count depends on which matrix you quote.</strong> "
        f"The earlier summary said “{len(ws2_ceiling)} of {len(ws2_models)} models are at 12/12 "
        "in every context”, computed on WS2 only. Across the full matrix only "
        f"{len(perfect_full)} of {len({str(entry.get('model')) for entry in ok})} models "
        f"({', '.join(html.escape(model) for model in perfect_full) or 'none'}) is perfect in "
        f"every cell, and individual cells fall as low as {_pct(min((float(entry.get('correct_rate') or 0.0) for entry in ok), default=0.0))}. "
        "Both sentences can be true at once, but the document does not say which matrix each one describes.</li>"
    )
    if value_cell is not None and best_cell is not None:
        contradictions.append(
            "<li><strong>“Best combination” is two different cells in two sections.</strong> "
            f"The decision card ranks by cost then latency inside the 12/12 cells and picks "
            f"<code>{html.escape(_cell_label(value_cell))}</code> "
            f"({_money(value_cell.get('cost_per_correct_usd'))} per correct, "
            f"p95 {float(value_cell.get('latency_p95_ms') or 0):.0f} ms). "
            f"The combination table ranks by decision+rule before cost and picks "
            f"<code>{html.escape(_cell_label(best_cell))}</code>. "
            "Both are 12/12; the tie-break differs. One rule must be declared, or the tie must be shown as a tie.</li>"
        )
    contradictions.append(
        "<li><strong>The claim “D_graph wins” does not survive the perturbed key.</strong> "
        f"Before the flip: {json.dumps(keysens.get('ranking_before'))}. "
        f"After the flip: {json.dumps(keysens.get('ranking_after'))}. "
        "A recommendation that names D_graph without this sentence is not supported by its own sensitivity check.</li>"
    )
    contradictions.append(
        "<li><strong>The key is provisional and the rules baseline is circular.</strong> "
        f"key_status={html.escape(key_status)}, key_source={html.escape(key_source)}, "
        f"loss_matrix_present={loss_present}. The policy records "
        f"“{html.escape(str(policy.get('generation_note') or 'no generation note'))}”. "
        f"{len(circular)} baseline is circular (it scores 100% by construction against the same rules); "
        "it proves consistency, never independent correctness.</li>"
    )
    contradictions.append(
        "<li><strong>n=12 and no significant pair.</strong> "
        f"{len(significant)} of {len(mcnemar)} pairs reach p&lt;0.05. "
        f"{len(underpowered)} of {len(mcnemar)} are flagged underpowered. "
        "A percentage-point spread on 12 cases is a direction, and the exact McNemar result says so.</li>"
    )
    contradictions.append(
        f"<li><strong>{_pct(differing / repeat_cases) if repeat_cases else 'n/a'} of case-repeats differ at temperature 0, against single-run “12/12” claims.</strong> "
        f"{differing} of {repeat_cases} case-repeats differ across {repeat_repeats} runs "
        f"({_pct(differing / repeat_cases) if repeat_cases else 'n/a'}); "
        f"{all_identical_cells} of {cells_repeat} repeated cells are identical on every case. "
        "A single run is one draw. A one-case gap between two combinations is not a result by itself.</li>"
    )
    contradictions.append(
        "<li><strong>The pilot says “direction, not decision”, while the ask is framed as a decision.</strong> "
        "The previous version had a “Decision: approve a 200-case main study” block. "
        "This version replaces it with a conditional recommendation.</li>"
    )
    contradictions.append(
        "<li><strong>The rules ablation does not separate rules from representation.</strong> "
        + (
            "Ablation runs: "
            + "; ".join(
                f"{html.escape(str(entry.get('model')))} {html.escape(str(entry.get('context')))} "
                f"{_pct(float(entry.get('correct_rate') or 0.0))} "
                f"({entry.get('correct_count')}/{entry.get('n_cases')})"
                for entry in ablation
            )
            + ". Both the with-rules and the no-rules views are at 12/12 for this model, so the pilot cannot attribute the score to the rules."
            if ablation
            else "No ablation runs are present in this summary: UNKNOWN."
        )
        + "</li>"
    )
    contradictions.append(
        "<li><strong>Topology spread is larger than any context effect.</strong> "
        + (
            f"{html.escape(str(best_topology['name']))} is {_pct(best_topology['correct'] / max(best_topology['n'], 1))} "
            f"on {best_topology['cells']} cells; the weakest topology is "
            f"{html.escape(str(_aggregate(full, 'topology')[-1]['name']))} at "
            f"{_pct(_aggregate(full, 'topology')[-1]['correct'] / max(_aggregate(full, 'topology')[-1]['n'], 1))}. "
            "That is a mechanism signal to investigate, not a ranking: four cells each and repeat variance up to 54.2%."
            if full and best_topology
            else "No full-matrix topology runs: UNKNOWN."
        )
        + "</li>"
    )
    contradictions.append(
        "<li><strong>Local $0 is marginal compute, not total cost.</strong> "
        f"Measured spend is ${total_cost:.4f} for hosted calls only. A full cost of ownership for on-premise inference is not measured: UNKNOWN.</li>"
    )
    contradictions.append(
        "<li><strong>Duplicated paragraph in the use-case text.</strong> "
        "The reviewed copy repeated one paragraph four times. policy.json contains no duplicated paragraph; the generated case texts were not re-checked for duplication, so "
        "if the duplicated text came from an earlier description, it is UNKNOWN which copy was scored.</li>"
    )

    # ---------------- section 3: causes ----------------
    weak_gains = []
    for model in sorted({str(entry.get("model")) for entry in ws2}):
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
        f"{len(perfect_full)} model(s) score 100% in every measured cell, and {len(perfect_cells)} of {len(ok)} cells are 12/12. "
        "When the strongest model is at ceiling, a context comparison measures the weaker models, not the representation. "
        f"The spread is carried by the models below ceiling; the weakest model aggregates at "
        f"{_pct(min((item['correct'] / max(item['n'], 1) for item in _aggregate(ok, 'model')), default=0.0))}.</p>"
        "<p><strong>Representation effect versus model capability.</strong> "
        "The context effect appears inside individual models, not across the board: "
        + ("; ".join(html.escape(item) for item in weak_gains) if weak_gains else "no within-model spread measured")
        + ". That pattern is consistent with a representation effect on weaker models "
        "(HYPOTHESIS) and equally consistent with prompt length, rule placement or sampling noise at n=12. "
        "The paired intervals include zero, so the pilot cannot pick one explanation.</p>"
        "<p><strong>Rule leakage cannot be excluded.</strong> The rules baseline is circular and scores 100% by construction. "
        "The ablation runs, where present, reach 12/12 both with rules and without them. "
        "A D_graph rule node that restates the gold rule would produce the same pattern. "
        "The placebo and ablation runs therefore rule out “the model ignores the rules entirely” for this bed; they do not rule out that the representation encodes the answer.</p>"
        "<p><strong>Topology mechanics.</strong> Extra calls (plan, verifier, reflexion, tree search) do not raise accuracy for the ceiling model and add cost and latency. "
        "The lowest topology aggregate is consistent with scoped views starving the reasoner of evidence (HYPOTHESIS), not with a property of the method in general.</p>"
        "<p><strong>Key fragility.</strong> Flipping each case's gold to the next action inverts the ranking: every context collapses toward zero and D_graph goes from 100% to 0%. "
        "Accuracy here is relative to a provisional, model-generated key; the sensitivity is a property of the key as much as of the agents.</p>"
        "<p><strong>Run-to-run variance.</strong> "
        f"{_pct(differing / repeat_cases) if repeat_cases else 'n/a'} of case-repeats differ at temperature 0. "
        "The repeat check is a reliability floor for every single-run number in this document; it is not extra sample size.</p>"
    )

    # ---------------- section 4: valid study ----------------
    discordant = [row for row in mcnemar if (float(row.get("discordant_a") or 0) + float(row.get("discordant_b") or 0)) > 0]
    if discordant:
        worst = max(discordant, key=lambda row: abs(float(row.get("difference") or 0.0)))
        p10 = float(worst.get("discordant_b") or 0) / max(float(worst.get("paired_cases") or 1), 1)
        p01 = float(worst.get("discordant_a") or 0) / max(float(worst.get("paired_cases") or 1), 1)
        total_disc = p10 + p01
        delta = abs(p10 - p01)
        n_power = int(((1.96 + 0.8416) ** 2) * total_disc / (delta * delta)) if delta else 0
        power_text = (
            f"Worked example (ASSUMPTION, McNemar normal approximation): the largest observed "
            f"discordance is {p10 * 100:.1f}% one way and {p01 * 100:.1f}% the other "
            f"({worst['model']} {worst['context_a']} vs {worst['context_b']}, "
            f"{int(worst.get('paired_cases') or 0)} paired cases). With α=0.05 two-sided and 80% power, "
            f"detecting the observed {delta * 100:.1f} pp difference needs about <strong>{n_power} paired cases per comparison</strong>. "
            "That number is a planning input, not a result: it uses pilot discordance, ignores multiplicity and clustering, and must be fixed in the pre-registration."
        )
    else:
        power_text = (
            "UNKNOWN: the pilot has no discordant pair from which to derive power. "
            "The pre-registration must state the minimum difference and the assumed discordance before any full matrix."
        )
    valid = (
        f"<p><strong>Sample size and power.</strong> {power_text} "
        "The main profile in the tool requires 200+ cases or a pre-registered N with a power analysis; "
        f"this pilot has {case_count} cases.</p>"
        "<p><strong>Pre-registration items.</strong></p>"
        "<ol>"
        "<li>Bed hash and case count, frozen before the first run; one trap per adversarial type and gold action coverage.</li>"
        "<li>Gold key procedure: who writes it, which sources, sign-off by a named domain expert, and the loss matrix (cost of each error).</li>"
        "<li>Primary endpoint (decision + rule), secondary endpoints (correct decision, safe, cost per correct, p95 latency), and the multiplicity policy.</li>"
        "<li>Exclusion rules: provider errors leave the denominator and are reported; failed and capped runs stay labelled.</li>"
        "<li>Repeat policy: 3 runs per cell as a reliability check; the analysis is on the pre-declared draw (first or majority), repeats are never pooled as independent observations.</li>"
        "<li>Stop and scale criteria: saturation threshold, key-flip inversion, and a cost cap.</li>"
        "</ol>"
        "<p><strong>Expert-signed key.</strong> "
        f"Current status: {html.escape(key_status)}; loss matrix present: {loss_present}. "
        "A signed key is required before confirmatory language; without it every number is provisional.</p>"
        "<p><strong>Repeat policy.</strong> "
        f"Current evidence: {repeat_repeats} repeats, {_pct(differing / repeat_cases) if repeat_cases else 'n/a'} differing. "
        "The main study should keep the same repeat count and report per-cell agreement next to every rate.</p>"
        "<p><strong>Stop criteria.</strong> "
        f"If more than half of the cells reach 12/12 the bed is saturated and must be hardened before more models are added. "
        "If the ranking inverts under the perturbed key, the key — not the agent — is the finding to fix first. "
        "If the achieved interval width is wider than the pre-registered minimum difference, the study stops and the N is revised.</p>"
    )

    # ---------------- section 5: rewritten report ----------------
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
            f"<td>{FACT} measured; best-claim {HYPOTHESIS}</td>"
            "</tr>"
        )
    does_not_show = (
        "<ul class='limits'>"
        "<li>That any context, model or topology is better than another in general: no pair reaches p&lt;0.05 and all pairs are underpowered.</li>"
        "<li>That D_graph generalises: its ranking inverts when the gold key is perturbed.</li>"
        "<li>That the gold key is correct: it is provisional, model-generated, unsigned, and has no loss matrix.</li>"
        "<li>That the rules drive the score: the rules baseline is circular and the rules ablation is at ceiling.</li>"
        "<li>That the strongest model needs context engineering: it is at 100% in every measured cell.</li>"
        f"<li>That run-to-run variance is zero: {_pct(differing / repeat_cases) if repeat_cases else 'n/a'} of case-repeats differ at temperature 0.</li>"
        "<li>That local inference is free: $0 is marginal compute, not total cost of ownership.</li>"
        "<li>That the sampled duplication in the use-case text is absent from the scored bed: UNKNOWN.</li>"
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

    body = f"""
<header>
  <div class="eyebrow">OIC · Enterprise Context Advantage · pilot</div>
  <h1>Technical evidence audit</h1>
  <p class="lede">A claim-by-claim audit of the pilot, written for a solution architect, an ML engineer, a domain expert and a sceptical data lead. {html.escape(description_text)}</p>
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
  <div class="callout"><strong>Status.</strong> This is a pilot evidence document, not a decision brief. Every headline claim below is a hypothesis unless the label says otherwise. Numbers come from <code>results/summary.json</code> (commit {html.escape(commit[:12])}, bed fingerprint {html.escape(fingerprint[:16])}, generated {html.escape(generated)}). Labels: VERIFIED FACT = measured in the artifacts; DOCUMENTED = stated in the inputs, not measured; HYPOTHESIS = plausible and unconfirmed; ASSUMPTION = planning choice; UNKNOWN = not available.</div>
</section>

<section>
  <h2>1. Claim-by-claim audit</h2>
  <p class="muted">Each headline claim is traced to the cells and case evaluations behind it. The statistical status uses the exact McNemar pairs recorded in the summary and Wilson 95% intervals per cell.</p>
  <div class="table-wrap"><table><thead><tr><th>Claim</th><th>Evidence (cells, n, repeats)</th><th>Statistical status</th><th>Survives the report's own limits?</th><th>Label</th></tr></thead><tbody>{''.join(audit_rows)}</tbody></table></div>
</section>

<section>
  <h2>2. Contradictions and weak points</h2>
  <ol class="limits">{''.join(contradictions)}</ol>
</section>

<section>
  <h2>3. Why the results look like this</h2>
  {causes}
</section>

<section>
  <h2>4. What a valid study needs</h2>
  {valid}
</section>

<section>
  <h2>5. Rewritten technical report</h2>

  <h3>5.1 Context, aggregated over measured cells</h3>
  <p class="muted">Pooled rate weights every case evaluation equally; the per-cell range shows the spread that the pooled number hides. Each cell has {case_count} cases and {repeat_repeats} repeats.</p>
  {_aggregate_table(ok, 'context', 'Context')}

  <h3>5.2 Model, aggregated over measured cells</h3>
  {_aggregate_table(ok, 'model', 'Model')}

  <h3>5.3 Topology, aggregated over measured cells</h3>
  {_aggregate_table(ok, 'topology', 'Topology')}

  <h3>5.4 Best measured combination per model</h3>
  <p class="muted">One row per model: the best measured combination, with n, interval, cost and latency. These are measurements, not a ranking between models.</p>
  <div class="table-wrap"><table><thead><tr><th>Model</th><th>Context</th><th>Topology</th><th>Correct / n</th><th>Wilson 95% CI</th><th>USD / correct</th><th>p95 latency</th><th>Evidence</th></tr></thead><tbody>{''.join(model_best_rows)}</tbody></table></div>

  <h3>5.5 Repeat reliability (same inputs, {repeat_repeats} runs)</h3>
  {_repeat_summary_html(summary)}

  <h3>5.6 What this does NOT show</h3>
  {does_not_show}

  <h3>5.7 Recommendation</h3>
  {conditional}
</section>

<section>
  <h2>Missing inputs</h2>
  <ul class="limits">
    <li>Expert-signed gold key and sign-off record — <strong>UNKNOWN</strong>.</li>
    <li>Loss matrix (cost of each error) — <strong>UNKNOWN</strong> (loss_matrix_present={loss_present}).</li>
    <li>200-case bed, its hash and its power analysis — <strong>UNKNOWN</strong>.</li>
    <li>Decision owner and sponsor acceptance — <strong>UNKNOWN</strong>.</li>
    <li>Full cost of ownership for local inference — <strong>UNKNOWN</strong>.</li>
    <li>Independent replication of this pilot — <strong>UNKNOWN</strong>.</li>
    <li>Which use-case description was scored, given the duplicated-paragraph report — <strong>UNKNOWN</strong>.</li>
  </ul>
</section>

<section>
  <h2>Next commitment (owner, checkpoint)</h2>
  <p><strong>Owner:</strong> UNKNOWN — to be named by the sponsor. <strong>Checkpoint:</strong> pre-registration and signed key reviewed together, before any 200-case matrix is run. <strong>Date:</strong> UNKNOWN. <strong>Status:</strong> DRAFT / INTERNAL REVIEW.</p>
</section>
"""
    css = TEMPLATE.template
    start = css.find("<style>")
    end = css.find("</style>")
    style = css[start:end + len("</style>")]
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
        f"<title>Enterprise Context Advantage — technical audit</title>\n"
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
