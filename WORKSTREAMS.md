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

Acceptance: at least 5 cases; the four adversarial types present; a policy that declares two to
five actions; every `required_kind` declared; every declared action is a gold decision (twice when
the non-trap cases can supply it); the two key engines agree on every case; `bed test` all checks
pass; the key is `PROVISIONAL`.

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

The nine are not renamings of one pipeline. The fidelity matrix below says what each one
actually does, and what it is not:

| Topology | Mechanism | What it is not |
|---|---|---|
| `single_call` | one prompt, one answer | a baseline, not a reasoning claim |
| `react` | catalog without payloads; `ACTION: search("terms")` reads the permitted view; observation feeds the next prompt | external retrieval or a web tool |
| `plan_execute` | 2–4 structured plan steps; the code executes each step and then decides | a formal planner |
| `supervisor` | three role-scoped views (evidence, policy, risk); synthesis sees the notes, not the full records | independent agents |
| `verifier` | separate proposal + verdict; accept, reject, malformed, missing and unknown verdicts are explicit | a formal verifier |
| `fixed_pipeline` | typed facts -> typed rule -> final answer; each stage receives only the previous field | a free-form prompt chain |
| `reflexion` | proposal, verdict, reflection on rejection, one retry | unbounded self-reflection |
| `tree_of_thoughts` | two-level beam: 3 root lenses, score, prune to 2, expand the 2, score, decide | exhaustive tree search |
| `state_machine` | explicit transition table: INTAKE -> gap/unknown -> ESCALATE, else CHECK -> uncertain/unknown -> ESCALATE, else DECIDE | a learned state model |

If a run reports every context and every topology at the same 100%, the bed is saturated:
the report says so and does not claim a topology difference.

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

## Test-model groups

The models under comparison belong to three independent groups:

| Group | Backend | Role |
|---|---|---|
| `local` | Ollama | local / on-prem, $0 at list price |
| `curvebend` | CurveBend / OpenAI-compatible | primary generation path and hosted comparison |
| `watsonx` | watsonx.ai | hosted comparison for WS3/WS4 |

```bash
oic-bench all --group curvebend                 # only the primary group
oic-bench all --group curvebend --group watsonx # two groups, local off
oic-bench all --no-group watsonx                # everything except watsonx
```

Each group is on or off on its own. A disabled group requires no credential, endpoint or model
list. An enabled group whose credential is absent is recorded in `results/selection.json` and in
the report's skipped table with a reason such as `missing environment variable: WATSONX_APIKEY`;
it is not a failed run and it is not a zero. On a TTY the run asks one question per group.

## Order and the full matrix

```bash
oic-bench all          # WS1 -> WS2 -> WS3 -> WS4 -> ablation -> placebo -> score -> report
oic-bench all --full   # WS1 -> WS2 -> every context × topology × selected model -> ...
oic-bench all --full --fraction 0.25   # a labelled 25% design, not the full matrix
```

`all` stops before any model call if WS1 fails. The report has a **Workstreams** section
that states which workstreams were measured and which were not. A full run covers
4 contexts × 9 topologies × every selected model with the provider group carried on every
manifest; the report gives a context × model view per group with correct / decision+rule in
every cell, a combination leaderboard over context × topology × model with rule citation,
needless escalations and missed decisive actions, a **safe is not useful** table, and cost per
correct answer per cell and per group with the local-TCO/build caveat. If the full matrix is too
large, `--fraction` runs a deterministic subset and every manifest and the report label it
`fractional`; it is never reported as full.
