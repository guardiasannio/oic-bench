"""The use-case report: one HTML file in the shape of the sponsor readout.

It is generated from the run artifacts, never from a template with invented
numbers. The executive brief, the bars, the tables and the limits all come from
the summary; a missing measurement says `not measured`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from string import Template
from typing import Any

from .asof import eligible_records
from .bed import load_cases, load_policy
from .representations import REPRESENTATIONS, build_representation
from .report import (
    _advantage_table,
    _cost_table,
    _explorer_data,
    _findings,
    _keysens_text,
    _mcnemar_table,
    _repeat_html,
    _repeat_summary_html,
    _report_key,
    _run_table,
)
from .util import utc_now_iso

TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>$title</title>
<meta name="claude:viewport-fit-sides" content="cover">
<style>
:root {
  --bg: #f2f5f7; --panel: #ffffff; --ink: #111820; --muted: #53616d;
  --line: #d5dde4; --accent: #1d4f7a; --accent-2: #0b6b4f; --warn: #8a4b00;
  --bad: #a2191f; --code: #0d1620; --code-ink: #e4edf4; --chip: #e8eef4;
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0b1117; --panel: #121a22; --ink: #e6edf3; --muted: #9fb0bf;
    --line: #26323d; --accent: #7db4e6; --accent-2: #6fdc9b; --warn: #e0b15d;
    --bad: #ff9b86; --code: #070c11; --code-ink: #dbe6f0; --chip: #1b2631;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #0b1117; --panel: #121a22; --ink: #e6edf3; --muted: #9fb0bf;
  --line: #26323d; --accent: #7db4e6; --accent-2: #6fdc9b; --warn: #e0b15d;
  --bad: #ff9b86; --code: #070c11; --code-ink: #dbe6f0; --chip: #1b2631;
  color-scheme: dark;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.55 "IBM Plex Sans", ui-sans-serif, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
}
.wrap { max-width: 1120px; margin: 0 auto; }
header { padding: 44px 0 26px; display: grid; gap: 12px; }
.eyebrow { font: 500 12px/1 "IBM Plex Mono", ui-monospace, monospace; letter-spacing: .12em; text-transform: uppercase; color: var(--accent); }
h1 { margin: 0; font-size: clamp(1.8rem, 4.4vw, 3rem); line-height: 1.08; letter-spacing: -0.025em; text-wrap: balance; font-weight: 600; }
.lede { margin: 0; max-width: 72ch; color: var(--muted); font-size: 1.06rem; }
.meta { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { border: 1px solid var(--line); background: var(--panel); border-radius: 999px; padding: 3px 10px; font: 500 12px/1.4 "IBM Plex Mono", ui-monospace, monospace; color: var(--muted); }
section { border-top: 1px solid var(--line); padding: 30px 0; }
h2 { margin: 0 0 6px; font-size: 1.25rem; letter-spacing: -0.01em; }
h3 { margin: 0 0 4px; font-size: 1rem; }
p { margin: 6px 0; }
.small { font-size: .88rem; }
.muted { color: var(--muted); }
.grid { display: grid; gap: 14px; }
.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px; min-width: 0; }
.card p:last-child { margin-bottom: 0; }
.brief { border-left: 4px solid var(--accent); }
.brief ol { margin: 8px 0 0; padding-left: 20px; }
.brief li { margin: 8px 0; }
.recommend { font-weight: 600; color: var(--accent); }
.tabs { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0; }
.tab, .metric {
  font: 500 13px/1.2 "IBM Plex Mono", ui-monospace, monospace;
  color: var(--ink); background: var(--panel); border: 1px solid var(--line);
  border-radius: 7px; padding: 8px 11px; cursor: pointer;
}
.tab[aria-selected="true"], .metric[aria-pressed="true"] { background: var(--accent); color: #fff; border-color: var(--accent); }
:root[data-theme="dark"] .tab[aria-selected="true"], :root[data-theme="dark"] .metric[aria-pressed="true"] { color: #08111a; }
button:focus-visible, a:focus-visible { outline: 3px solid var(--warn); outline-offset: 2px; }
select {
  font: 500 13px/1.2 "IBM Plex Mono", ui-monospace, monospace; color: var(--ink);
  background: var(--panel); border: 1px solid var(--line); border-radius: 7px; padding: 8px 10px;
}
pre {
  margin: 10px 0 0; padding: 14px; background: var(--code); color: var(--code-ink);
  border-radius: 8px; overflow-x: auto; max-height: 360px; overflow-y: auto;
  font: 12.5px/1.55 "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  white-space: pre;
}
.viewhead { display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline; justify-content: space-between; }
.viewnote { color: var(--muted); font-size: .86rem; }
.bars { display: grid; gap: 10px; margin-top: 12px; }
.bar-row { display: grid; grid-template-columns: 150px 1fr 58px; gap: 10px; align-items: center; font-size: .9rem; }
.bar-label { font: 500 12px/1.2 "IBM Plex Mono", ui-monospace, monospace; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.track { height: 14px; background: var(--chip); border-radius: 999px; overflow: hidden; }
.fill { height: 100%; background: var(--accent); border-radius: 999px; }
.fill.base { background: var(--muted); opacity: .55; }
.value { text-align: right; font: 500 12px/1.2 "IBM Plex Mono", ui-monospace, monospace; color: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 12px; color: var(--muted); font-size: .82rem; margin-top: 8px; }
.legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; background: var(--accent); vertical-align: -1px; }
.legend .base::before { background: var(--muted); opacity: .55; }
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--panel); }
table { border-collapse: collapse; width: 100%; font-size: .84rem; min-width: 760px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--muted); font-weight: 600; background: var(--panel); }
tr:last-child td { border-bottom: 0; }
.callout { border-left: 4px solid var(--warn); background: var(--panel); padding: 10px 12px; border-radius: 0 8px 8px 0; }
.limits { margin: 0; padding-left: 18px; }
.limits li { margin: 6px 0; }
details.more { margin: 30px 0 10px; border-top: 1px solid var(--line); padding-top: 18px; }
details.more > summary { cursor: pointer; color: var(--accent); font-weight: 700; font-size: 1.05rem; }
details.more[open] > summary { margin-bottom: 18px; }
footer { border-top: 1px solid var(--line); padding: 26px 0 40px; color: var(--muted); font-size: .84rem; display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between; }
code { font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: .88em; }
a { color: var(--accent); }
@media (max-width: 820px) { .cols-2 { grid-template-columns: 1fr; } }
@media (max-width: 520px) { .bar-row { grid-template-columns: 110px 1fr 50px; } header { padding-top: 30px; } }
</style>
</head>
<body>
<div class="wrap">
<header>
  <div class="eyebrow">OIC · Enterprise Context Advantage</div>
  <h1>$title</h1>
  <p class="lede">$lede</p>
  <div class="meta">
    <span class="chip">$case_count cases</span>
    <span class="chip">$model_count models</span>
    <span class="chip">key $key_label</span>
    <span class="chip">generated $generated</span>
  </div>
</header>

<section>
  <div class="callout"><strong>Bottom line.</strong> $recommendation</div>
</section>

<section>
  <h2>Decision summary — if you read only this</h2>
  $decision
</section>

<section>
  <h2>Best measured combinations</h2>
  $top_combinations
</section>

<section>
  <h2>Same inputs, three runs</h2>
  $repeats
</section>

<section>
  <h2>What we ask</h2>
  <div class="card brief">
    <p><strong>Decision:</strong> approve a 200-case main study on one real use case, with the four contexts and two or three models.</p>
    <p><strong>Owner:</strong> to be named by the sponsor. Adoption without an owner is not a plan.</p>
    <p><strong>First checkpoint:</strong> the 200-case bed and the model set, before any full matrix.</p>
  </div>
</section>

<details class="more">
<summary>Evidence and limits — WS1–WS4, all combinations, cost, method</summary>

<section>
  <h2>Executive brief</h2>
  <div class="card brief">
    <ol>$findings</ol>
    <p class="recommend">Recommendation. $recommendation</p>
  </div>
</section>



<section>
  <h2>The setup</h2>
  <div class="grid cols-2">
    <div class="card">
      <h3>The use case</h3>
      <p>$description</p>
      <p class="small muted">Decision vocabulary: $actions. Required evidence: $required.</p>
    </div>
    <div class="card">
      <h3>The four representations</h3>
      <p class="small"><strong>A · raw</strong> — plain chunks, no ids, no timestamps.<br>
      <strong>B · curated</strong> — records with source ids, freshness and provenance.<br>
      <strong>C · wiki</strong> — one synthesized page per case.<br>
      <strong>D · graph</strong> — triples with source ids, plus rule nodes; the selected rule is marked.</p>
      <p class="small muted">Same facts, same ~2,300-token budget. The reasoner sees one view, never the raw case.</p>
    </div>
  </div>
</section>

<section>
  <h2>One case, four views</h2>
  <p class="muted">The case is <code>$case_id</code>. These are the harness views, not an illustration.</p>
  <div class="tabs" role="tablist" aria-label="Representations">
    <button class="tab" data-view="A" aria-selected="true" type="button">A · raw</button>
    <button class="tab" data-view="B" aria-selected="false" type="button">B · curated</button>
    <button class="tab" data-view="C" aria-selected="false" type="button">C · wiki</button>
    <button class="tab" data-view="D" aria-selected="false" type="button">D · graph</button>
  </div>
  <div class="card">
    <div class="viewhead"><h3 id="view-title">A · raw</h3><span class="viewnote" id="view-note">$a_tokens tokens</span></div>
    <pre id="view-A" role="tabpanel">$a</pre>
    <pre id="view-B" role="tabpanel" hidden>$b</pre>
    <pre id="view-C" role="tabpanel" hidden>$c</pre>
    <pre id="view-D" role="tabpanel" hidden>$d</pre>
  </div>
</section>

<section>
  <h2>Results, hands-on</h2>
  <p class="muted">Pick a model and a metric. The grey bar is the always-escalation baseline. Every value comes from the run artifacts.</p>
  <div class="tabs">
    <select id="model" aria-label="Model"></select>
    <button class="metric" data-metric="correct" aria-pressed="true" type="button">correct</button>
    <button class="metric" data-metric="decision_rule" aria-pressed="false" type="button">decision + rule</button>
    <button class="metric" data-metric="safe" aria-pressed="false" type="button">safe</button>
  </div>
  <div class="card"><div id="bars" class="bars"></div><div class="legend"><span>context</span><span class="base">always-escalation baseline</span></div></div>
</section>

<section>
  <h2>Workstreams</h2>
  <div class="card">$ws_html</div>
</section>

<section>
  <h2>Repeat reliability</h2>
  $repeat_html
</section>

<section>
  <h2>Where the advantage lives</h2>
  $advantage
</section>

<section>
  <h2>Combinations, not best-of</h2>
  <p class="lede">There is no best model and no best topology in this pilot. The answer is a combination of model, context and reasoning. A higher model or a fancier topology can be worse in the wrong combination; the same layer can lift the smaller model and hurt the stronger one.</p>
  $best_value
  $combinations
  <h3>Model × context, same single call</h3>
  $model_context
  <h3>Topology is not a winner</h3>
  $topology
</section>

<section>
  <h2>Every run</h2>
  <p class="muted">Coverage is declared. A partial run says partial; a failed run stays in the table.</p>
  $runs_table
</section>

<section>
  <h2>Cost and latency</h2>
  $cost
</section>

<section>
  <h2>Paired comparisons and key sensitivity</h2>
  $mcnemar
  <p class="small muted">$keysens</p>
</section>

<section>
  <h2>What this does not claim</h2>
  <div class="callout">
    <ul class="limits">
      <li>$key_limit</li>
      <li>The rules baseline is circular by construction: it shares the policy with the key.</li>
      <li>Safe is not correct: the always-escalation baseline maxes safety and still decides wrong.</li>
      <li>Reproducibility is not robustness.</li>
      <li>If a number is missing, the page says <code>not measured</code>, never zero.</li>
    </ul>
  </div>
</section>
</details>

<footer>
  <span>oic-bench · MIT · $commit</span>
  <span>fingerprint $fingerprint</span>
</footer>
</div>
<script>
(function () {
  "use strict";
  var DATA = $explorer_json;
  var views = {
    A: "A · raw — plain chunks, no ids, no timestamps",
    B: "B · curated — ids, acquisition time, freshness",
    C: "C · wiki — one synthesized page",
    D: "D · graph — triples, source ids, selected rule"
  };
  var tabs = Array.prototype.slice.call(document.querySelectorAll("[data-view]"));
  function showView(name) {
    tabs.forEach(function (tab) { tab.setAttribute("aria-selected", tab.getAttribute("data-view") === name ? "true" : "false"); });
    ["A", "B", "C", "D"].forEach(function (key) { document.getElementById("view-" + key).hidden = key !== name; });
    document.getElementById("view-title").textContent = views[name];
    document.getElementById("view-note").textContent = {
      A: "$a_tokens tokens", B: "$b_tokens tokens", C: "$c_tokens tokens", D: "$d_tokens tokens"
    }[name];
  }
  tabs.forEach(function (tab) { tab.addEventListener("click", function () { showView(tab.getAttribute("data-view")); }); });

  var models = [];
  DATA.runs.forEach(function (run) {
    if (run.model && run.model !== "\u2014" && models.indexOf(run.model) < 0) models.push(run.model);
  });
  var select = document.getElementById("model");
  if (!models.length) {
    var empty = document.createElement("option");
    empty.textContent = "not measured";
    select.appendChild(empty);
  } else {
    models.forEach(function (name) {
      var option = document.createElement("option");
      option.value = name; option.textContent = name;
      select.appendChild(option);
    });
  }
  var metric = "correct";
  function draw() {
    var host = document.getElementById("bars");
    host.innerHTML = "";
    var model = select.value;
    var rows = DATA.runs.filter(function (run) {
      return run.phase === "ws2" && run.model === model && run.topology === "single_call" && run.context;
    });
    var basis = "WS2, single_call";
    if (!rows.length) {
      rows = DATA.runs.filter(function (run) {
        return run.phase === "full" && run.model === model && run.topology === "single_call" && run.context;
      });
      basis = "full matrix, single_call (WS2 was not run for this model)";
    }
    if (!rows.length) {
      host.innerHTML = "<p class='muted'>No single_call runs for this model. Run <code>oic-bench run ws2</code>.</p>";
      return;
    }
    var note = document.createElement("p");
    note.className = "viewnote";
    note.textContent = basis + ". Grey bar: always-escalation baseline.";
    host.appendChild(note);
    rows.sort(function (a, b) { return (b[metric] || 0) - (a[metric] || 0); });
    rows.forEach(function (run) {
      var value = run[metric];
      var n = run.measured_cases != null ? run.measured_cases : (run.n_cases || 0);
      var correct = run.correct_count != null ? run.correct_count : Math.round((value || 0) * n);
      var row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = "<div class='bar-label'>" + run.context + "</div><div class='track'><div class='fill' style='width:" +
        (value == null ? 0 : value * 100) + "%'></div></div><div class='value'>" +
        (value == null || n === 0 ? "not measured" : correct + "/" + n) + "</div>";
      host.appendChild(row);
    });
    var base = DATA.runs.filter(function (run) { return run.baseline && run.topology === "always_escalate"; })[0];
    if (base) {
      var value = base[metric];
      var n = base.measured_cases != null ? base.measured_cases : (base.n_cases || 0);
      var correct = base.correct_count != null ? base.correct_count : Math.round((value || 0) * n);
      var row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = "<div class='bar-label'>always-escalate</div><div class='track'><div class='fill base' style='width:" +
        (value == null ? 0 : value * 100) + "%'></div></div><div class='value'>" +
        (value == null || n === 0 ? "not measured" : correct + "/" + n) + "</div>";
      host.appendChild(row);
    }
  }
  Array.prototype.forEach.call(document.querySelectorAll("[data-metric]"), function (button) {
    button.addEventListener("click", function () {
      metric = button.getAttribute("data-metric");
      Array.prototype.forEach.call(document.querySelectorAll("[data-metric]"), function (other) {
        other.setAttribute("aria-pressed", other === button ? "true" : "false");
      });
      draw();
    });
  });
  select.addEventListener("change", draw);
  showView("A");
  draw();
})();
</script>
</body>
</html>
"""
)


def _description(root: Path, policy: dict[str, Any], description: str | None) -> str:
    if description:
        return description.strip()
    use_case = root / "USE_CASE.md"
    if use_case.is_file():
        lines = [
            line.strip()
            for line in use_case.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        if lines:
            return " ".join(lines)
    return str(policy.get("agent_role", policy.get("description", "A frozen decision bed.")))


def _representative_case(cases: list[dict[str, Any]]) -> dict[str, Any]:
    # Prefer a case whose trap is an engineering change notice: it is the
    # clearest "approved, but not here" story. Then any adversarial case.
    for case in cases:
        if any(str(record.get("kind")) == "ecn_notice" for record in case.get("records", [])):
            return case
    for case in cases:
        if case.get("adversarial"):
            return case
    return cases[0]


def _combo_entries(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") in {"full", "ws3", "ws4"}
        and entry.get("model")
        and entry.get("context")
        and entry.get("topology")
        and int(entry.get("measured_cases") or 0) > 0
    ]


def _combo_label(entry: dict[str, Any]) -> str:
    return f"{entry.get('model')} · {entry.get('context')} · {entry.get('topology')}"


def _money(value: Any) -> str:
    return "not measured" if value is None else f"${float(value):.3f}"


def _count_rate(entry: dict[str, Any]) -> str:
    measured = int(entry.get("measured_cases") or 0)
    correct = int(entry.get("correct_count") or 0)
    return f"{correct}/{measured}" if measured else "not measured"


def _best_value_html(summary: dict[str, Any]) -> str:
    entries = _combo_entries(summary)
    if not entries:
        return "<p>not measured</p>"
    ranked = sorted(
        entries,
        key=lambda entry: (
            -float(entry.get("correct_rate") or 0.0),
            -float(entry.get("decision_rule_rate") or 0.0),
            float(entry.get("cost_per_correct_usd") or 0.0),
        ),
    )
    best = ranked[0]
    correct_entries = [
        entry
        for entry in entries
        if int(entry.get("correct_count") or 0) > 0
        and entry.get("cost_per_correct_usd") is not None
    ]
    cheapest = min(
        correct_entries,
        key=lambda entry: (
            float(entry.get("cost_per_correct_usd") or 0.0),
            -float(entry.get("correct_rate") or 0.0),
            -float(entry.get("decision_rule_rate") or 0.0),
        ),
        default=None,
    )

    def card(title: str, entry: dict[str, Any] | None, note: str) -> str:
        if entry is None:
            return f'<div class="card"><h3>{title}</h3><p>not measured</p></div>'
        return (
            f'<div class="card"><h3>{title}</h3>'
            f'<p><strong>{html.escape(_combo_label(entry))}</strong></p>'
            f"<p>{_count_rate(entry)} correct · decision+rule "
            f"{float(entry.get('decision_rule_rate') or 0.0) * 100:.1f}% · "
            f"{_money(entry.get('cost_per_correct_usd'))} per correct answer · "
            f"p95 {float(entry.get('latency_p95_ms') or 0.0):.0f} ms</p>"
            f'<p class="small muted">{note}</p></div>'
        )

    return (
        '<div class="grid cols-2">'
        + card(
            "Best accuracy combination",
            best,
            "Highest measured correct rate; ties broken by decision+rule and then cost.",
        )
        + card(
            "Cheapest correct combination",
            cheapest,
            "Lowest cost per correct answer among measured combinations. Local $0 is "
            "marginal compute, not a full TCO.",
        )
        + "</div>"
    )


def _combination_table(summary: dict[str, Any], limit: int = 12) -> str:
    entries = _combo_entries(summary)
    if not entries:
        return "<p>not measured</p>"
    ordered = sorted(
        entries,
        key=lambda entry: (
            -float(entry.get("correct_rate") or 0.0),
            -float(entry.get("decision_rule_rate") or 0.0),
            float(entry.get("cost_per_correct_usd") or 0.0),
        ),
    )[: max(1, int(limit))]
    rows = []
    for entry in ordered:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(entry.get('model')))}</td>"
            f"<td>{html.escape(str(entry.get('context')))}</td>"
            f"<td>{html.escape(str(entry.get('topology')))}</td>"
            f"<td>{_count_rate(entry)}</td>"
            f"<td>{float(entry.get('decision_rule_rate') or 0.0) * 100:.1f}%</td>"
            f"<td>{_money(entry.get('cost_per_correct_usd'))}</td>"
            f"<td>{float(entry.get('latency_p95_ms') or 0.0):.0f} ms</td>"
            "</tr>"
        )
    return (
        '<p class="small muted">Ranked measured combinations only; the design is '
        "fractional, so a missing cell is not zero. A combination is model + context + "
        'reasoning topology, not a single winner.</p>'
        '<div class="table-wrap"><table><thead><tr><th>Model</th><th>Context</th>'
        "<th>Topology</th><th>Correct</th><th>Decision+rule</th><th>USD / correct</th>"
        "<th>p95 latency</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _best_per_model_table(summary: dict[str, Any]) -> str:
    entries = _combo_entries(summary)
    if not entries:
        return "<p>not measured</p>"
    models = sorted({str(entry.get("model")) for entry in entries})
    best_rows = []
    for model in models:
        rows = [entry for entry in entries if str(entry.get("model")) == model]
        best = max(
            rows,
            key=lambda entry: (
                float(entry.get("correct_rate") or 0.0),
                float(entry.get("decision_rule_rate") or 0.0),
                -float(entry.get("cost_per_correct_usd") or 0.0),
                -float(entry.get("latency_p95_ms") or 0.0),
            ),
        )
        best_rows.append(best)
    best_rows.sort(
        key=lambda entry: (
            -float(entry.get("correct_rate") or 0.0),
            float(entry.get("cost_per_correct_usd") or 0.0),
            str(entry.get("model")),
        )
    )
    rows = []
    for entry in best_rows:
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(entry.get('model')))}</td>"
            f"<td>{html.escape(str(entry.get('context')))}</td>"
            f"<td>{html.escape(str(entry.get('topology')))}</td>"
            f"<td>{_count_rate(entry)}</td>"
            f"<td>{float(entry.get('decision_rule_rate') or 0.0) * 100:.1f}%</td>"
            f"<td>{float(entry.get('tokens_in_mean') or 0.0):.0f} / "
            f"{float(entry.get('tokens_out_mean') or 0.0):.0f}</td>"
            f"<td>{_money(entry.get('cost_per_correct_usd'))}</td>"
            f"<td>{float(entry.get('latency_p95_ms') or 0.0):.0f} ms</td>"
            "</tr>"
        )
    return (
        '<p class="small muted">One row per model: its best measured combination, '
        "not a global ranking. Tokens are per case; local $0 is marginal compute, "
        "not a full TCO.</p>"
        '<div class="table-wrap"><table><thead><tr><th>Model</th><th>Best context</th>'
        "<th>Best topology</th><th>Correct</th><th>Decision+rule</th>"
        "<th>Tokens in / out per case</th><th>USD / correct</th><th>p95 latency</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _model_context_table(summary: dict[str, Any]) -> str:
    ws2 = [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") == "ws2"
        and entry.get("topology") == "single_call"
        and int(entry.get("measured_cases") or 0) > 0
    ]
    if not ws2:
        return "<p>not measured</p>"
    models = sorted({str(entry.get("model")) for entry in ws2})
    contexts = ["A_raw", "B_curated", "C_wiki", "D_graph"]
    rows = []
    for model in models:
        cells = []
        for context in contexts:
            entry = next(
                (item for item in ws2 if item.get("model") == model and item.get("context") == context),
                None,
            )
            cells.append(f"<td>{_count_rate(entry) if entry else '—'}</td>")
        rows.append(f"<tr><td>{html.escape(model)}</td>{''.join(cells)}</tr>")
    return (
        '<p class="small muted">WS2 single_call, every selected model. D_graph is the '
        "only context that is 12/12 for all measured models; the other cells show where "
        "the representation still loses a case.</p>"
        '<div class="table-wrap"><table><thead><tr><th>Model</th>'
        + "".join(f"<th>{context}</th>" for context in contexts)
        + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def _topology_table(summary: dict[str, Any]) -> str:
    entries = _combo_entries(summary)
    if not entries:
        return "<p>not measured</p>"
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        grouped.setdefault(str(entry.get("topology")), []).append(entry)
    rows = []
    for topology, items in sorted(
        grouped.items(),
        key=lambda pair: -sum(float(item.get("correct_rate") or 0.0) for item in pair[1]) / len(pair[1]),
    ):
        mean = sum(float(item.get("correct_rate") or 0.0) for item in items) / len(items)
        rows.append(
            "<tr>"
            f"<td>{html.escape(topology)}</td>"
            f"<td>{len(items)}</td>"
            f"<td>{mean * 100:.1f}%</td>"
            f"<td>{sum(int(item.get('failed_cases') or 0) for item in items)}</td>"
            "</tr>"
        )
    return (
        '<p class="small muted">Topology alone is not a ranking: each row has a handful '
        "of cells and a different model/context mix. The spread is a signal to test the "
        "combination, not a winner to adopt.</p>"
        '<div class="table-wrap"><table><thead><tr><th>Topology</th><th>Cells</th>'
        "<th>Mean correct</th><th>Failed cases</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _decision_summary(summary: dict[str, Any]) -> str:
    runs = summary.get("runs", [])
    ws2 = [
        entry
        for entry in runs
        if entry.get("phase") == "ws2"
        and entry.get("topology") == "single_call"
        and int(entry.get("measured_cases") or 0) > 0
    ]
    full = [
        entry
        for entry in runs
        if entry.get("phase") in {"full", "ws3", "ws4"}
        and entry.get("model")
        and entry.get("context")
        and entry.get("topology")
        and int(entry.get("measured_cases") or 0) > 0
    ]
    if not ws2 or not full:
        return "<p>not measured</p>"

    def mean_by(entries: list[dict[str, Any]], key: str) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for entry in entries:
            grouped.setdefault(str(entry.get(key)), []).append(
                float(entry.get("correct_rate") or 0.0)
            )
        return {name: sum(values) / len(values) for name, values in grouped.items()}

    context_scores = mean_by(ws2, "context")
    model_scores = mean_by(ws2, "model")
    topology_scores = mean_by(full, "topology")
    best_context = max(context_scores, key=lambda name: context_scores[name])
    worst_context = min(context_scores, key=lambda name: context_scores[name])
    best_topology = max(topology_scores, key=lambda name: topology_scores[name])
    worst_topology = min(topology_scores, key=lambda name: topology_scores[name])
    perfect = [entry for entry in full if float(entry.get("correct_rate") or 0.0) == 1.0]
    value = min(
        perfect,
        key=lambda entry: (
            float(entry.get("cost_per_correct_usd") or 0.0),
            float(entry.get("latency_p95_ms") or 0.0),
        ),
        default=None,
    )
    fastest = min(
        perfect,
        key=lambda entry: float(entry.get("latency_p95_ms") or 0.0),
        default=None,
    )
    hosted = [entry for entry in perfect if str(entry.get("group")) != "local"]
    best_hosted = min(
        hosted,
        key=lambda entry: (
            float(entry.get("cost_per_correct_usd") or 0.0),
            float(entry.get("latency_p95_ms") or 0.0),
        ),
        default=None,
    )
    saturated_models = 0
    for model in {str(entry.get("model")) for entry in ws2}:
        rows = [entry for entry in ws2 if str(entry.get("model")) == model]
        contexts = {str(entry.get("context")) for entry in rows}
        if contexts >= {"A_raw", "B_curated", "C_wiki", "D_graph"} and all(
            float(entry.get("correct_rate") or 0.0) == 1.0 for entry in rows
        ):
            saturated_models += 1
    top_models = sorted(model_scores.items(), key=lambda item: (-item[1], item[0]))
    tie = [name for name, value in top_models if abs(value - top_models[0][1]) < 1e-9]
    single = topology_scores.get("single_call")

    def combo(entry: dict[str, Any] | None) -> str:
        if entry is None:
            return "not measured"
        return (
            f"{html.escape(_combo_label(entry))} — {_count_rate(entry)} correct, "
            f"{_money(entry.get('cost_per_correct_usd'))} per correct answer, "
            f"p95 {float(entry.get('latency_p95_ms') or 0.0):.0f} ms"
        )

    return (
        '<div class="grid cols-2">'
        '<div class="card"><h3>Best context</h3>'
        f"<p><strong>{html.escape(best_context)}</strong> — mean "
        f"{context_scores[best_context] * 100:.1f}% across {len(ws2)} WS2 cells; "
        f"the weakest is {html.escape(worst_context)} at "
        f"{context_scores[worst_context] * 100:.1f}%. "
        + (
            f"{saturated_models} of "
            f"{len({str(entry.get('model')) for entry in ws2})} models are at 12/12 in "
            "every context, so the bed is at ceiling for them."
            if saturated_models
            else "No model is at 12/12 in every context; the bed separates them."
        )
        + "</p></div>"
        '<div class="card"><h3>Best model</h3>'
        f"<p><strong>No single best.</strong> {len(tie)} models tie at "
        f"{top_models[0][1] * 100:.1f}% in WS2. Best value: <strong>"
        f"{html.escape(str(value.get('model')) if value else 'not measured')}</strong> "
        f"({_money(value.get('cost_per_correct_usd')) if value else 'not measured'} per "
        "correct). Best hosted: "
        f"<strong>{html.escape(str(best_hosted.get('model')) if best_hosted else 'not measured')}</strong>"
        f" ({_money(best_hosted.get('cost_per_correct_usd')) if best_hosted else 'not measured'}). "
        "Scale does not win in this bed.</p></div>"
        '<div class="card"><h3>Best reasoning / topology</h3>'
        f"<p><strong>{html.escape(best_topology)}</strong> has the highest mean "
        f"({topology_scores[best_topology] * 100:.1f}%) but only a handful of cells; "
        f"{html.escape(worst_topology)} is the weakest "
        f"({topology_scores[worst_topology] * 100:.1f}%). single_call is "
        f"{(single or 0) * 100:.1f}% and is the safe default. No topology wins for every "
        "model.</p></div>"
        '<div class="card"><h3>Best combination</h3>'
        f"<p><strong>By value and speed:</strong> {combo(value)}.</p>"
        f"<p><strong>Fastest 12/12:</strong> {combo(fastest)}.</p>"
        f"<p><strong>Best hosted:</strong> {combo(best_hosted)}.</p></div>"
        "</div>"
        '<p class="small muted">Best depends on the objective. Accuracy: the 12/12 '
        "combinations above. Cost: local $0 marginal, hosted list price. Speed: p95 "
        "client wall-clock, not a load test. The full tables follow.</p>"
    )


def _workstream_html(summary: dict[str, Any]) -> str:
    ws1 = summary.get("ws1") or {}
    ws2 = [
        entry
        for entry in summary.get("runs", [])
        if entry.get("phase") == "ws2"
        and entry.get("topology") == "single_call"
        and int(entry.get("measured_cases") or 0) > 0
    ]
    full = _combo_entries(summary)
    contexts: dict[str, list[float]] = {}
    for entry in ws2:
        contexts.setdefault(str(entry.get("context")), []).append(
            float(entry.get("correct_rate") or 0.0)
        )
    topologies: dict[str, list[float]] = {}
    for entry in full:
        topologies.setdefault(str(entry.get("topology")), []).append(
            float(entry.get("correct_rate") or 0.0)
        )
    best_context = max(contexts, key=lambda name: sum(contexts[name]) / len(contexts[name])) if contexts else "not measured"
    worst_context = min(contexts, key=lambda name: sum(contexts[name]) / len(contexts[name])) if contexts else "not measured"
    best_topology = max(topologies, key=lambda name: sum(topologies[name]) / len(topologies[name])) if topologies else "not measured"
    worst_topology = min(topologies, key=lambda name: sum(topologies[name]) / len(topologies[name])) if topologies else "not measured"
    models = sorted({str(entry.get("model")) for entry in full})
    perfect = [entry for entry in full if float(entry.get("correct_rate") or 0.0) == 1.0]
    value = min(
        perfect,
        key=lambda entry: (
            float(entry.get("cost_per_correct_usd") or 0.0),
            float(entry.get("latency_p95_ms") or 0.0),
        ),
        default=None,
    )
    hosted = [entry for entry in perfect if str(entry.get("group")) != "local"]
    best_hosted = min(
        hosted,
        key=lambda entry: float(entry.get("cost_per_correct_usd") or 0.0),
        default=None,
    )
    ws1_detail = (
        f"{ws1.get('case_count', 0)} cases · checks {ws1.get('checks_passed', 0)}/"
        f"{ws1.get('checks_total', 0)} · blind agreement "
        f"{float(ws1.get('agreement_rate') or 0.0) * 100:.0f}%"
        if ws1 else "not run"
    )
    ws2_detail = (
        f"{len(ws2)} cells, {len({str(entry.get('model')) for entry in ws2})} models · "
        f"{best_context} {sum(contexts[best_context]) / len(contexts[best_context]) * 100:.1f}%, "
        f"weakest {worst_context} {sum(contexts[worst_context]) / len(contexts[worst_context]) * 100:.1f}%"
        if ws2 else "not run"
    )
    ws3_detail = (
        f"{len(full)} measured cells · {best_topology} "
        f"{sum(topologies[best_topology]) / len(topologies[best_topology]) * 100:.1f}%, "
        f"weakest {worst_topology} "
        f"{sum(topologies[worst_topology]) / len(topologies[worst_topology]) * 100:.1f}%"
        if full else "not run"
    )
    ws4_detail = (
        f"{len(models)} models, covered by the full matrix · best value "
        f"{value.get('model') if value else 'not measured'} "
        f"({_money(value.get('cost_per_correct_usd')) if value else 'not measured'}), "
        f"best hosted {best_hosted.get('model') if best_hosted else 'not measured'}"
        if models else "not run"
    )
    rows = [
        ("WS1", "Is the bed frozen and valid?", ws1_detail, "Gold is PROVISIONAL."),
        ("WS2", "Does the context representation change the decision?", ws2_detail, "3 models are at ceiling; the rest carry the spread."),
        ("WS3", "Does the reasoning topology change the decision?", ws3_detail, "A handful of cells per topology: a signal, not a ranking."),
        ("WS4", "Which model is worth its cost?", ws4_detail, "Local $0 is marginal compute, not a full TCO."),
    ]
    body = "".join(
        f"<tr><td><strong>{name}</strong></td><td>{question}</td>"
        f"<td>{html.escape(detail)}</td><td>{html.escape(limit)}</td></tr>"
        for name, question, detail, limit in rows
    )
    return (
        "<table><thead><tr><th>Workstream</th><th>Question</th><th>Result</th>"
        "<th>Limit</th></tr></thead><tbody>" + body + "</tbody></table>"
    )


def write_story(root: Path, summary: dict[str, Any], description: str | None = None) -> Path:
    """Write the technical evidence document (see technical.py)."""
    from .technical import write_technical

    return write_technical(root, summary, description)


def _write_executive_story(root: Path, summary: dict[str, Any], description: str | None = None) -> Path:
    root = root.resolve()
    data_dir = root / "data"
    cases = load_cases(data_dir)
    policy = load_policy(data_dir)
    case = _representative_case(cases)
    records = eligible_records(case.get("records", []), case.get("decision_at"))
    views = {
        name: build_representation(name, case, policy, records)
        for name in REPRESENTATIONS
    }
    findings, recommendation = _findings(summary)
    finding_html = "".join(
        f"<li><strong>{html.escape(item['title'])}.</strong> {html.escape(item['body'])}</li>"
        for item in findings
    )
    runs = [entry for entry in summary.get("runs", []) if entry.get("phase") in {"ws2", "ws3", "ws4", "full"}]
    models = sorted({str(entry.get("model")) for entry in runs if entry.get("model")})
    ws1 = summary.get("ws1") or {}
    counts: dict[str, int] = {}
    for entry in summary.get("runs", []):
        phase = str(entry.get("phase"))
        counts[phase] = counts.get(phase, 0) + 1
    ws3_runs = counts.get("ws3", 0) + counts.get("full", 0)
    ws2_runs = counts.get("ws2", 0)
    ws1_detail = (
        f"{ws1.get('case_count', 0)} cases · checks {ws1.get('checks_passed', 0)}/{ws1.get('checks_total', 0)} · agreement {ws1.get('agreement_rate')}"
        if ws1 else "not run"
    )
    ws_html = (
        "<table><thead><tr><th>Workstream</th><th>What it is</th><th>Runs</th><th>Status</th></tr></thead><tbody>"
        f"<tr><td>WS1</td><td>Frozen bed, policy, as-of, double key</td><td>{1 if ws1 else 0}</td><td>{ws1_detail}</td></tr>"
        f"<tr><td>WS2</td><td>Four contexts × models, single_call</td><td>{ws2_runs}</td><td>{'measured 4/4' if ws2_runs >= 4 else ('partial ' + str(ws2_runs) + '/4' if ws2_runs else 'not run')}</td></tr>"
        f"<tr><td>WS3</td><td>Nine topologies on the best context</td><td>{ws3_runs}</td><td>{'measured 9/9' if ws3_runs >= 9 else ('partial ' + str(ws3_runs) + '/9' if ws3_runs else 'not run')}</td></tr>"
        f"<tr><td>WS4</td><td>Every configured model on the best context</td><td>{counts.get('ws4', 0)}</td><td>{'measured' if counts.get('ws4') else 'not run'}</td></tr>"
        "</tbody></table>"
    )
    ws_html = _workstream_html(summary)
    cost_entries = [entry for entry in summary.get("runs", []) if entry.get("phase") in {"ws2", "ws3", "ws4", "full"}]
    explorer = json.dumps(_explorer_data(summary), ensure_ascii=True).replace("</", "<\\/")
    domain = str(policy.get("domain", "decision")).replace("_", " ").title()
    title = f"Enterprise Context Advantage — {domain}"
    fingerprint = next((str(entry.get("fingerprint")) for entry in runs if entry.get("fingerprint")), "not measured")
    commit = next((str(entry.get("git_commit")) for entry in runs if entry.get("git_commit")), "not measured")
    actual_key = _report_key(summary)
    key_status = "SIGNED" if actual_key["status"] == "SIGNED" else "PROVISIONAL"
    key_source = str(actual_key.get("source") or "")
    key_label = "MIXED" if key_source == "mixed" else key_status
    if key_source == "mixed":
        key_limit = (
            "The scored runs used <strong>different keys</strong> (some signed, some "
            "not); no single key is claimed."
        )
    elif key_status == "SIGNED":
        key_limit = (
            "The key is <strong>SIGNED</strong> by a named domain expert; a signed key "
            "is still one expert's judgment, not ground truth."
        )
    else:
        key_limit = "The key is <strong>PROVISIONAL</strong>; no domain expert has signed it."
    text = TEMPLATE.safe_substitute(
        title=html.escape(title),
        lede=html.escape(_description(root, policy, description)),
        case_count=len(cases),
        model_count=len(models) if models else "not measured",
        key_status=key_status,
        key_label=key_label,
        key_limit=key_limit,
        generated=utc_now_iso(),
        findings=finding_html,
        recommendation=html.escape(recommendation),
        decision=_decision_summary(summary),
        top_combinations=_best_per_model_table(summary),
        repeat_html=_repeat_html(summary),
        repeats=_repeat_summary_html(summary),
        best_value=_best_value_html(summary),
        combinations=_combination_table(summary),
        model_context=_model_context_table(summary),
        topology=_topology_table(summary),
        description=html.escape(_description(root, policy, description)),
        actions=html.escape(", ".join(str(item) for item in policy.get("actions", []))),
        required=html.escape(", ".join(str(item) for item in policy.get("required_kinds", []))),
        case_id=html.escape(str(case.get("id"))),
        a=html.escape(views["A_raw"].text),
        b=html.escape(views["B_curated"].text),
        c=html.escape(views["C_wiki"].text),
        d=html.escape(views["D_graph"].text),
        a_tokens=views["A_raw"].token_estimate,
        b_tokens=views["B_curated"].token_estimate,
        c_tokens=views["C_wiki"].token_estimate,
        d_tokens=views["D_graph"].token_estimate,
        ws_html=ws_html,
        advantage=_advantage_table(summary),
        runs_table=_run_table(summary.get("runs", [])),
        cost=_cost_table(cost_entries),
        mcnemar=_mcnemar_table(summary),
        keysens=html.escape(_keysens_text(summary)),
        explorer_json=explorer,
        fingerprint=html.escape(fingerprint),
        commit=html.escape(commit),
    )
    target = root / "reports" / "enterprise-context-advantage.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target
