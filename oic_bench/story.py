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
  <h2>Executive brief</h2>
  <div class="card brief">
    <ol>$findings</ol>
    <p class="recommend">Recommendation. $recommendation</p>
  </div>
</section>

<section>
  <h2>What we ask</h2>
  <div class="card brief">
    <p><strong>Decision:</strong> approve a 200-case main study on one real use case, with the four contexts and two or three models.</p>
    <p><strong>Owner:</strong> to be named by the sponsor. Adoption without an owner is not a plan.</p>
    <p><strong>First checkpoint:</strong> the 200-case bed and the model set, before any full matrix.</p>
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
  <h2>Where the advantage lives</h2>
  $advantage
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


def write_story(root: Path, summary: dict[str, Any], description: str | None = None) -> Path:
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
