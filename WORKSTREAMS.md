# Workstreams WS1–WS4

Every workstream has one command, one run directory, one manifest and one acceptance
condition. `oic-bench all` runs them in order; `oic-bench all --full` replaces WS3/WS4 with
the full context × topology × model matrix.

## WS1 — Frozen bed

**Question:** is the test bed valid, frozen, and fair at the decision time?

```bash
oic-bench bed build          # validate, write data/derived/
oic-bench bed test           # as-of, views, budget, key agreement
oic-bench run ws1            # both, plus results/ws1-bed-*/manifest.json
```

Outputs: `data/derived/answer_key.json`, `data/derived/graph.txt`, `data/derived/wiki.md`,
`data/derived/rules.md`, `results/ws1-bed-*/manifest.json`, `results/ws1-bed-*/bed.csv`.

Acceptance: at least 5 cases; the four adversarial types present; every `required_kind`
declared; the two key engines agree on every case; `bed test` all checks pass; the key is
`PROVISIONAL`.

## WS2 — Context comparison

**Question:** does the representation of the same evidence change the decision?

```bash
oic-bench run ws2 --model <model>
```

Four representations (`A_raw`, `B_curated`, `C_wiki`, `D_graph`) × every selected model ×
`single_call` × every case. Outputs: four run directories per model, each with
`cases.csv`, `raw.jsonl` (per-step prompt/output hashes and notes), `manifest.json`.

Acceptance: every representation has a complete run (coverage 100% of the cases), at the
same declared token budget; truncation is flagged.

## WS3 — Reasoning topology

**Question:** does the reasoning architecture change the result on the best context?

```bash
oic-bench run ws3 --model <model>
```

Nine topologies (`single_call`, `react`, `plan_execute`, `supervisor`, `verifier`,
`fixed_pipeline`, `reflexion`, `tree_of_thoughts`, `state_machine`) on the best WS2 context,
for every selected model. Outputs: nine run directories per model, each with `cases.csv`,
`raw.jsonl` (per-step prompt/output hashes, stage labels and notes) and `manifest.json`.

The nine are not renamings of one pipeline. `react` runs a search action, receives an
observation and then decides. `tree_of_thoughts` uses three different branch lenses, scores
them and prunes to the highest-scoring branch. `state_machine` is a guarded graph: an
evidence-gap guard can stop at INTAKE, and a check guard fails closed before DECIDE.

Acceptance: all nine topologies present for every selected model; verifier failures are
fail-open on unparseable verdicts and labelled; multi-call token and step totals are reported.

## WS4 — Model sweep

**Question:** does the effect hold across model sizes and families?

```bash
oic-bench run ws4
```

Every configured model on the best context, `single_call`. Outputs: one run directory per
model.

Acceptance: every configured model has a run; if only one model is configured, the report
says so instead of inventing a size sweep.

## Order and the full matrix

```bash
oic-bench all          # WS1 -> WS2 -> WS3 -> WS4 -> ablation -> placebo -> score -> report
oic-bench all --full   # WS1 -> WS2 -> every context × topology × model -> ablation -> placebo
```

`all` stops before any model call if WS1 fails. The report has a **Workstreams** section
that states which workstreams were measured and which were not.
