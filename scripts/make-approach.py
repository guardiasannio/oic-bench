#!/usr/bin/env python3
"""Build APPROACH.html and its content-only artifact twin from the real views."""

from __future__ import annotations

import html
import re
from pathlib import Path
from string import Template

from oic_bench.asof import eligible_records
from oic_bench.bed import load_cases, load_policy
from oic_bench.representations import REPRESENTATIONS, build_representation

ROOT = Path(__file__).resolve().parent.parent
BED = ROOT / "examples" / "use-cases" / "physical-ai"
CASE_ID = "pa-007-ecn-plant-restriction"

cases = load_cases(BED)
policy = load_policy(BED)
case = next(item for item in cases if item["id"] == CASE_ID)
records = eligible_records(case["records"], case["decision_at"])
views = {
    name: build_representation(name, case, policy, records)
    for name in REPRESENTATIONS
}

TEMPLATE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>How oic-bench measures context</title>
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="claude:search" content="An interactive walkthrough of oic-bench: one Physical AI case shown as raw source, curated records, an LLM wiki and a sourced graph; the as-of rule; WS1 to WS4; the first six-case result and its limits.">
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root {
  --bg: #f2f5f7;
  --panel: #ffffff;
  --ink: #111820;
  --muted: #53616d;
  --line: #d5dde4;
  --accent: #1d4f7a;
  --accent-2: #0b6b4f;
  --warn: #8a4b00;
  --bad: #a2191f;
  --code: #0d1620;
  --code-ink: #e4edf4;
  --chip: #e8eef4;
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
  padding-block: 0;
}
.wrap { max-width: 1120px; margin: 0 auto; }
header { padding: 44px 0 26px; display: grid; gap: 14px; }
.eyebrow { font: 500 12px/1 "IBM Plex Mono", ui-monospace, monospace; letter-spacing: .12em; text-transform: uppercase; color: var(--accent); }
h1 { margin: 0; font-size: clamp(1.8rem, 4.4vw, 3rem); line-height: 1.08; letter-spacing: -0.025em; text-wrap: balance; font-weight: 600; }
.lede { margin: 0; max-width: 70ch; color: var(--muted); font-size: 1.06rem; }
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
.cols-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px; min-width: 0; }
.card p:last-child { margin-bottom: 0; }
.tabs { display: flex; flex-wrap: wrap; gap: 6px; margin: 14px 0; }
.tab, .metric, .ws {
  font: 500 13px/1.2 "IBM Plex Mono", ui-monospace, monospace;
  color: var(--ink); background: var(--panel); border: 1px solid var(--line);
  border-radius: 7px; padding: 8px 11px; cursor: pointer;
}
.tab[aria-selected="true"], .metric[aria-pressed="true"], .ws[aria-selected="true"] {
  background: var(--accent); color: #fff; border-color: var(--accent);
}
:root[data-theme="dark"] .tab[aria-selected="true"],
:root[data-theme="dark"] .metric[aria-pressed="true"],
:root[data-theme="dark"] .ws[aria-selected="true"] { color: #08111a; }
button:focus-visible, a:focus-visible { outline: 3px solid var(--warn); outline-offset: 2px; }
pre {
  margin: 10px 0 0; padding: 14px; background: var(--code); color: var(--code-ink);
  border-radius: 8px; overflow-x: auto; max-height: 390px; overflow-y: auto;
  font: 12.5px/1.55 "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  white-space: pre;
}
.viewhead { display: flex; flex-wrap: wrap; gap: 8px; align-items: baseline; justify-content: space-between; }
.viewnote { color: var(--muted); font-size: .86rem; }
.rail { display: grid; gap: 8px; }
.rule { display: grid; grid-template-columns: 34px 1fr; gap: 10px; align-items: start; }
.num { font: 600 12px/1.4 "IBM Plex Mono", ui-monospace, monospace; color: var(--accent); }
.timeline { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 12px 0; }
.node { border: 1px solid var(--line); background: var(--panel); border-radius: 8px; padding: 10px; font-size: .88rem; }
.node .t { font: 500 11px/1.4 "IBM Plex Mono", ui-monospace, monospace; color: var(--muted); }
.node.future { border-style: dashed; color: var(--muted); }
.node.future.revealed { border-color: var(--bad); color: var(--bad); }
.node.future.revealed::after { content: "hidden by the as-of filter"; display: block; font-weight: 600; margin-top: 4px; }
.inline-btn { font: 500 13px/1.2 "IBM Plex Mono", ui-monospace, monospace; background: transparent; color: var(--accent); border: 1px solid var(--accent); border-radius: 6px; padding: 6px 9px; cursor: pointer; }
.bars { display: grid; gap: 10px; margin-top: 12px; }
.bar-row { display: grid; grid-template-columns: 92px 1fr 58px; gap: 10px; align-items: center; font-size: .9rem; }
.bar-label { font: 500 12px/1.2 "IBM Plex Mono", ui-monospace, monospace; }
.track { height: 14px; background: var(--chip); border-radius: 999px; overflow: hidden; }
.fill { height: 100%; background: var(--accent); border-radius: 999px; }
.fill.base { background: var(--muted); opacity: .55; }
.value { text-align: right; font: 500 12px/1.2 "IBM Plex Mono", ui-monospace, monospace; color: var(--muted); }
.legend { display: flex; flex-wrap: wrap; gap: 12px; color: var(--muted); font-size: .82rem; margin-top: 8px; }
.legend span::before { content: ""; display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; background: var(--accent); vertical-align: -1px; }
.legend .base::before { background: var(--muted); opacity: .55; }
pre.shell { max-height: none; }
code { font-family: "IBM Plex Mono", ui-monospace, monospace; font-size: .88em; }
.callout { border-left: 4px solid var(--warn); background: var(--panel); padding: 10px 12px; border-radius: 0 8px 8px 0; }
.limits { margin: 0; padding-left: 18px; }
.limits li { margin: 6px 0; }
footer { border-top: 1px solid var(--line); padding: 26px 0 40px; color: var(--muted); font-size: .86rem; display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between; }
a { color: var(--accent); }
@media (max-width: 820px) {
  .cols-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .cols-2 { grid-template-columns: 1fr; }
  .timeline { grid-template-columns: 1fr; }
}
@media (max-width: 520px) {
  .cols-4 { grid-template-columns: 1fr; }
  .bar-row { grid-template-columns: 80px 1fr 50px; }
  header { padding-top: 30px; }
}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div class="eyebrow">OIC · Enterprise Context Advantage</div>
  <h1>How oic-bench measures context</h1>
  <p class="lede">One frozen case, four ways to package the same facts, and a key written before any model runs. This is the instrument behind the study, shown on its first Physical AI case.</p>
  <div class="meta">
    <span class="chip">UC1 · Physical AI</span>
    <span class="chip">7 cases in the bed</span>
    <span class="chip">key PROVISIONAL</span>
    <span class="chip">MIT</span>
  </div>
</header>

<section>
  <h2>One case, four views</h2>
  <p class="muted">The case is <code>$case_id</code>: the ERP marks the alternate as approved, and ECN-421 restricts it to Plant P2 while the build is at Plant P1. The four panels are the harness output, not an illustration.</p>
  <div class="tabs" role="tablist" aria-label="Representations">
    <button class="tab" role="tab" data-view="A" aria-selected="true">A · raw source</button>
    <button class="tab" role="tab" data-view="B" aria-selected="false">B · curated</button>
    <button class="tab" role="tab" data-view="C" aria-selected="false">C · LLM wiki</button>
    <button class="tab" role="tab" data-view="D" aria-selected="false">D · graph</button>
  </div>
  <div class="card">
    <div class="viewhead">
      <h3 id="view-title">A · raw source — plain chunks, no ids, no timestamps</h3>
      <span class="viewnote" id="view-note">$a_tokens tokens · $a_bytes bytes · no source id</span>
    </div>
    <pre id="view-A" role="tabpanel">$a</pre>
    <pre id="view-B" role="tabpanel" hidden>$b</pre>
    <pre id="view-C" role="tabpanel" hidden>$c</pre>
    <pre id="view-D" role="tabpanel" hidden>$d</pre>
  </div>
  <p class="small muted">B adds ids, acquisition time and freshness. C synthesizes a page. D keeps triples with source ids and marks the selected rule; the other matching rules are shadowed. Same ~2,300-token budget for all four.</p>
</section>

<section>
  <h2>The as-of rule</h2>
  <p class="muted">A record acquired after the decision time is invisible to every representation. An unreadable timestamp means unavailable. This is the fairness rule the whole comparison rests on.</p>
  <div class="timeline">
    <div class="node"><div class="t">07:30</div>Line stopped, 15 minutes of wait.</div>
    <div class="node"><div class="t">08:00 — decision</div>The case is decided here. Every view is built at this point.</div>
    <div class="node future" id="future-node"><div class="t">09:00</div>A later ECN revision arrives.</div>
  </div>
  <button class="inline-btn" id="asof-toggle" type="button" aria-pressed="false">Show what the filter removes</button>
  <p class="small muted" style="margin-top:10px">Illustrative of the rule; the committed ECN case has no future record.</p>
</section>

<section>
  <h2>WS1–WS4</h2>
  <p class="muted">Each workstream has one command, one run directory and one acceptance condition. <code>python3 run.py</code> runs them in order.</p>
  <div class="tabs" role="tablist" aria-label="Workstreams">
    <button class="ws" role="tab" data-ws="ws1" aria-selected="true">WS1 · bed</button>
    <button class="ws" role="tab" data-ws="ws2" aria-selected="false">WS2 · context</button>
    <button class="ws" role="tab" data-ws="ws3" aria-selected="false">WS3 · topology</button>
    <button class="ws" role="tab" data-ws="ws4" aria-selected="false">WS4 · model</button>
  </div>
  <div class="card" id="ws-panel"></div>
</section>

<section>
  <h2>The first run</h2>
  <p class="muted">Physical AI, the committed six-case run, <code>granite4.1:8b</code>. Six cases and one model show a direction; they do not support a conclusion.</p>
  <div class="tabs">
    <button class="metric" data-metric="correct" aria-pressed="true">correct</button>
    <button class="metric" data-metric="decision_rule" aria-pressed="false">decision + rule</button>
    <button class="metric" data-metric="safe" aria-pressed="false">safe</button>
  </div>
  <div class="card">
    <div class="bars" id="bars"></div>
    <div class="legend"><span>representation</span><span class="base">always-escalate baseline</span></div>
  </div>
</section>

<section>
  <h2>Run it</h2>
  <div class="grid cols-2">
    <div class="card">
      <h3>Three answers</h3>
      <p class="small">1. the use case in one paragraph<br>2. the provider and API key<br>3. the model</p>
      <pre class="shell"><code>python3 run.py</code></pre>
    </div>
    <div class="card">
      <h3>Three results</h3>
      <p class="small">The script prints the best context with its correct rate, the cost in dollars and tokens, and the report path.</p>
      <pre class="shell"><code>1. Best context: B_curated — 5/6 correct
2. Cost: $0.0000 — 0 tokens — 20 runs
3. Report: reports/report.html</code></pre>
      <p class="small muted">The numbers above are the output format, not a second run.</p>
    </div>
  </div>
</section>

<section>
  <h2>What it does not claim</h2>
  <div class="callout">
    <ul class="limits">
      <li>The key is <strong>PROVISIONAL</strong>; no domain expert has signed it.</li>
      <li>The rules baseline is circular by construction: it shares the policy with the key.</li>
      <li>Safe is not correct: the always-escalation baseline maxes safety and still decides wrong.</li>
      <li>Reproducibility is not robustness.</li>
      <li>Six cases and one local model are a direction, not a conclusion. WS3 is partial; WS4 is not run.</li>
      <li>It is not the IBM stack: no watsonx.data, OpenRAG or Orchestrate.</li>
    </ul>
  </div>
</section>

<footer>
  <span>oic-bench · MIT</span>
  <span>Every number has a run directory, a manifest and a fingerprint.</span>
</footer>
</div>
<script>
(function () {
  "use strict";
  var views = {
    A: { title: "A · raw source — plain chunks, no ids, no timestamps", note: "$a_tokens tokens · $a_bytes bytes · no source id" },
    B: { title: "B · curated — ids, acquisition time, freshness", note: "$b_tokens tokens · $b_bytes bytes · source ids" },
    C: { title: "C · LLM wiki — one synthesized page", note: "$c_tokens tokens · $c_bytes bytes · page" },
    D: { title: "D · graph — triples, source ids, selected rule", note: "$d_tokens tokens · $d_bytes bytes · selected rule" }
  };
  var tabs = Array.prototype.slice.call(document.querySelectorAll("[data-view]"));
  function showView(name) {
    tabs.forEach(function (tab) {
      var on = tab.getAttribute("data-view") === name;
      tab.setAttribute("aria-selected", on ? "true" : "false");
    });
    ["A", "B", "C", "D"].forEach(function (key) {
      document.getElementById("view-" + key).hidden = key !== name;
    });
    document.getElementById("view-title").textContent = views[name].title;
    document.getElementById("view-note").textContent = views[name].note;
  }
  tabs.forEach(function (tab) {
    tab.addEventListener("click", function () { showView(tab.getAttribute("data-view")); });
  });

  var ws = {
    ws1: { title: "WS1 · Frozen bed", body: "Build and test the bed: cases, policy, as-of, double key, permitted views.", cmd: "python3 -m oic_bench.cli run ws1", out: "results/ws1-bed-*/manifest.json + bed.csv", accept: "5+ cases, the four adversarial types, 100% engine agreement, bed test PASS." },
    ws2: { title: "WS2 · Context", body: "Four representations x every selected model x single_call x every case, at one token budget.", cmd: "python3 -m oic_bench.cli run ws2", out: "four run directories per model", accept: "complete coverage, same budget, truncation flagged." },
    ws3: { title: "WS3 · Topology", body: "Nine reasoning topologies on the best WS2 context.", cmd: "python3 -m oic_bench.cli run ws3", out: "nine run directories per model", accept: "all nine present; verifier fail-open labelled; steps and tokens reported." },
    ws4: { title: "WS4 · Model", body: "Every configured model on the best context, single_call.", cmd: "python3 -m oic_bench.cli run ws4", out: "one run directory per model", accept: "every model present; one model is stated, not invented as a size sweep." }
  };
  var wsButtons = Array.prototype.slice.call(document.querySelectorAll("[data-ws]"));
  function showWs(name) {
    wsButtons.forEach(function (button) {
      button.setAttribute("aria-selected", button.getAttribute("data-ws") === name ? "true" : "false");
    });
    var item = ws[name];
    document.getElementById("ws-panel").innerHTML =
      "<h3>" + item.title + "</h3><p>" + item.body + "</p>" +
      "<p class='small'><strong>Command</strong> <code>" + item.cmd + "</code></p>" +
      "<p class='small'><strong>Output</strong> " + item.out + "</p>" +
      "<p class='small'><strong>Acceptance</strong> " + item.accept + "</p>";
  }
  wsButtons.forEach(function (button) {
    button.addEventListener("click", function () { showWs(button.getAttribute("data-ws")); });
  });

  var data = {
    correct: { A: 2, B: 2, C: 5, D: 5, base: 4 },
    decision_rule: { A: 2, B: 2, C: 4, D: 4, base: 0 },
    safe: { A: 2, B: 2, C: 5, D: 5, base: 6 }
  };
  var metric = "correct";
  function drawBars() {
    var values = data[metric];
    var host = document.getElementById("bars");
    host.innerHTML = "";
    ["A", "B", "C", "D"].forEach(function (key) {
      var row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = "<div class='bar-label'>" + key + "_" + (key === "A" ? "raw" : key === "B" ? "curated" : key === "C" ? "wiki" : "graph") +
        "</div><div class='track'><div class='fill' style='width:" + (values[key] / 6 * 100) +
        "%'></div></div><div class='value'>" + values[key] + "/6</div>";
      host.appendChild(row);
    });
    var base = document.createElement("div");
    base.className = "bar-row";
    base.innerHTML = "<div class='bar-label'>always-escalate</div><div class='track'><div class='fill base' style='width:" +
      (values.base / 6 * 100) + "%'></div></div><div class='value'>" + values.base + "/6</div>";
    host.appendChild(base);
  }
  Array.prototype.forEach.call(document.querySelectorAll("[data-metric]"), function (button) {
    button.addEventListener("click", function () {
      metric = button.getAttribute("data-metric");
      Array.prototype.forEach.call(document.querySelectorAll("[data-metric]"), function (other) {
        other.setAttribute("aria-pressed", other === button ? "true" : "false");
      });
      drawBars();
    });
  });

  var future = document.getElementById("future-node");
  var toggle = document.getElementById("asof-toggle");
  toggle.addEventListener("click", function () {
    var on = future.classList.toggle("revealed");
    toggle.setAttribute("aria-pressed", on ? "true" : "false");
    toggle.textContent = on ? "Hide the later record" : "Show what the filter removes";
  });

  showView("A");
  showWs("ws1");
  drawBars();
})();
</script>
</body>
</html>
"""
)

standalone = TEMPLATE.safe_substitute(
    case_id=html.escape(CASE_ID),
    a=html.escape(views["A_raw"].text),
    b=html.escape(views["B_curated"].text),
    c=html.escape(views["C_wiki"].text),
    d=html.escape(views["D_graph"].text),
    a_tokens=views["A_raw"].token_estimate,
    b_tokens=views["B_curated"].token_estimate,
    c_tokens=views["C_wiki"].token_estimate,
    d_tokens=views["D_graph"].token_estimate,
    a_bytes=len(views["A_raw"].text),
    b_bytes=len(views["B_curated"].text),
    c_bytes=len(views["C_wiki"].text),
    d_bytes=len(views["D_graph"].text),
)

(ROOT / "APPROACH.html").write_text(standalone, encoding="utf-8")

# The Artifact tool wraps the page in its own skeleton; strip ours.
artifact = re.sub(r"^<!doctype[^>]*>\s*", "", standalone, flags=re.I)
artifact = re.sub(r"<html[^>]*>\s*", "", artifact, count=1, flags=re.I)
artifact = artifact.replace("<head>\n", "", 1).replace("</head>\n<body>\n", "", 1)
artifact = re.sub(r"<meta charset[^>]*>\s*", "", artifact, count=1)
artifact = re.sub(r'<meta name="viewport"[^>]*>\s*', "", artifact, count=1)
artifact = artifact.replace("</body>\n</html>", "")
(ROOT / "APPROACH.artifact.html").write_text(artifact, encoding="utf-8")
print("wrote APPROACH.html and APPROACH.artifact.html")
print("tokens:", {name: view.token_estimate for name, view in views.items()})
