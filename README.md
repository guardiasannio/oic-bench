# oic-bench

A reproducible, open-source harness for measuring whether **context engineering** improves agent
decisions when the model and the prompt are held fixed.

The same frozen facts are wrapped in four representations. One policy. Several reasoning
topologies. Three metrics: `correct`, `decision+rule`, `safe`. Every run produces a per-case CSV, a
JSON manifest with a harness fingerprint, and a self-contained HTML report that says what the data
does and does not support.

- Python 3.10+, **standard library only** for the core. No build step, no mandatory dependency.
- MIT licensed. No credentials in code, commits, logs or manifests.
- The bundled demo uses a deterministic `stub` backend. It is **plumbing, not evidence about a
  model**; the report labels it everywhere.

## Quickstart

```bash
python3 -m pip install -e .          # or just run `python3 -m oic_bench.cli`
oic-bench init                       # scaffold data/, results/, reports/, prereg/
oic-bench bed build                  # validate cases, graph, wiki, rules reference
oic-bench bed test                   # as-of rule, permitted views, token budget
oic-bench all --yes                  # ws2 -> ws4, ablation, placebo, score, report
open reports/report.html
```

The same run without installing the console script:

```bash
python3 -m oic_bench.cli init
python3 -m oic_bench.cli all --yes
```

On a terminal with no arguments, `oic-bench` offers a small interactive menu. With arguments, every
command is flag-driven and scriptable. Use `--workspace PATH` to keep runs out of the repository.

### Real models

```bash
oic-bench models list
oic-bench models add --local ollama:llama3.1
oic-bench models add --watsonx --key-env WATSONX_APIKEY --project <project-id>
oic-bench models add --openai-compatible https://example.invalid/v1 --key-env OPENAI_API_KEY
```

The harness reads credentials only from environment variables or a gitignored `.env`. The cost cap
is hard and per process:

```bash
oic-bench run ws2 --cap-usd 2 --repeats 2
```

Remote backends use `urllib` from the standard library. The demo, the tests and the example report
never make a network call.

## What is in the box

- **Frozen bed** — five synthetic agriculture cases with evidence records (`id`, `kind`,
  `acquired_at`, `payload`). Adversarial types: missing source, stale source, conflicting sources,
  hypothetical question.
- **As-of rule, fail-closed** — a record acquired after the decision time is invisible to every
  representation; an unreadable timestamp means unavailable.
- **Four representations at one budget** — `A_raw`, `B_curated`, `C_wiki`, `D_graph`, ~2300 tokens
  with a deterministic ~4 chars/token estimate and a declared truncation marker.
- **Double answer key** — a deterministic rules engine writes gold; a second blind engine sees only
  the policy. Agreement is reported and the key stays `PROVISIONAL` until an expert signs it.
- **Seven topologies** — `single_call`, `react`, `plan_execute`, `supervisor`, `verifier`,
  `fixed_pipeline`, `reflexion`. A verifier's unparseable verdict is fail-open, consistently.
- **Honest baselines** — `always_no_intervention`, `always_escalate`, `always_intervene`, and the
  deterministic rules engine declared as a **circular design premise**.
- **Artifacts** — CSV per case and manifest JSON per run (model, cost, fingerprint over bed+code,
  git commit, timestamp). Failed and capped runs are kept.
- **Statistics** — exact two-tailed McNemar on correct-only discordant pairs; key-sensitivity
  rescoring under perturbed gold keys, with a statement about whether the ranking survives.
- **Report** — one offline HTML file: executive brief, interactive explorer, where the advantage
  lives, full model × topology table with coverage, cost/latency, and the mandatory caveats.

## Philosophy

Context engineering is easy to sell and hard to measure. This harness tries to make the honest
comparison boring:

1. Freeze the facts. If the bed can change between runs, no comparison means anything.
2. Make time travel impossible. The as-of rule is the single most important fairness rule.
3. Hold the budget constant. A bigger context is not a better representation.
4. Keep the reasoner away from raw evidence. It sees a permitted view, not the case file.
5. Separate the key from the reasoner. Gold is computed before any model runs.
6. Report the floors. `always_escalate` maxes safety and solves nothing.
7. Pre-register. Post-hoc findings are labelled `EXPLORATORY`.
8. Keep failed runs. Deleting them is how benchmarks lie.
9. Compare paired, exact, and small. Five cases do not produce certainty.
10. Say what is circular, provisional, unmeasured or merely reproducible.

## The 10 design rules

These are not optional. The full text is in [`docs/oic-bench-spec.md`](docs/oic-bench-spec.md).

1. **Frozen test bed** — read-only cases with `id`, `kind`, `acquired_at`, `payload`; adversarial
   types required.
2. **As-of rule, fail-closed** — future records invisible; unreadable timestamp means unavailable.
3. **Four context representations** at the same declared token budget, with truncation flagged.
4. **Double-engine answer key** — deterministic gold plus blind validation; key is PROVISIONAL.
5. **Reasoning topologies** as pluggable runners, with tools restricted to the permitted view.
6. **Honest baselines** always reported, including the circular rules engine.
7. **Pre-registration** before a run batch; post-hoc results are EXPLORATORY.
8. **Run artifacts** — CSV + manifest with fingerprint, commit and timestamp; failed runs kept;
   temperature-0 repetitions check determinism.
9. **Statistics** — exact two-tailed McNemar on correct-only discordant pairs; key-sensitivity mode.
10. **Cost guardrails** — conservative list prices, hard per-process cap, credentials only from
    environment variables or a gitignored `.env`.

## Repository layout

```
oic_bench/            package and CLI
  bed_data/           bundled demo bed (also mirrored in data/)
data/cases/           five demo cases
data/policy.json      the policy that both key engines read
tests/                as-of, views, cost, McNemar, workspace, report
examples/             generated example report (offline, stub-backed)
scripts/check.sh      acceptance gate
```

## Status and honesty

The bundled example report is generated from the deterministic stub. It demonstrates the machinery
and the report format; it is **not** a finding about a real model. The gold key is provisional. The
rules baseline is circular by construction. Safe is not correct. Reproducibility is not robustness.
If a number is missing, the report says `not measured`, never zero.

## Use cases

- **Agriculture (bundled demo):** `data/cases/` and `data/policy.json`.
- **Physical AI — part substitution in kit assembly:** `examples/use-cases/physical-ai/`.
  A non-agricultural bed with `substitute` / `reject` / `escalate` and a missing process flow.

## Provenance and review

Source repository, factory, run and pull request: [`docs/PROVENANCE.md`](docs/PROVENANCE.md).
Review comments belong on **this** repository, on PR #2 and issue #1 — not on another project's
review thread.

## License

MIT. See [`LICENSE`](LICENSE).
