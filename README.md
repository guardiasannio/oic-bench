# oic-bench

A reproducible, open-source harness for measuring whether **context engineering** improves agent
decisions when the model and the prompt are held fixed.

The same frozen facts are wrapped in four representations. One policy. Several reasoning
topologies. Four metrics: `correct`, `decision+rule`, `rule cited`, `safe`, plus the counts that
keep safety honest: needless escalations and missed decisive actions (reported as missed
interventions when the policy declares a no-action action). Every run produces a per-case
CSV, a JSON manifest with a harness fingerprint, and a self-contained HTML report that says what the
data does and does not support.

- Python 3.10+, **standard library only** for the core. No build step, no mandatory dependency.
- MIT licensed. No credentials in code, commits, logs or manifests.
- The bundled demo uses a deterministic `stub` backend. It is **plumbing, not evidence about a
  model**; the report labels it everywhere.

One page for sponsors: [`EXECUTIVE-BRIEF.md`](EXECUTIVE-BRIEF.md). Interactive walkthrough:
[`APPROACH.html`](APPROACH.html) — the same case in four views, the as-of rule, WS1–WS4 and the first
result.

## For the OIC team — one script, three answers

A silent walkthrough is in `media/oic-bench-team-walkthrough.mp4` (captions on screen).

You need Python 3.10+ and one model endpoint. Nothing else is required.

```bash
git clone --branch gift https://github.com/guardiasannio/oic-bench.git
cd oic-bench
python3 run.py
```

It asks for three things:

1. the use case in one paragraph;
2. the provider and API key — IBM CurveBend / OpenAI-compatible, IBM watsonx, or local Ollama;
3. the model id.

Then it builds the frozen bed, runs **WS1–WS4**, writes `reports/report.html`, and prints three
results: the best context with its correct rate, the cost in dollars and tokens, and the report
path.

The credential is read with `getpass` and written only to a gitignored `.env` (mode 0600). It is
never printed, logged or committed.

If the model cannot produce a valid bed from the description, the script stops and says why; put
`data/cases/*.json` and `data/policy.json` in place and rerun, or use a stronger model.

## If you do not have a key yet

The script needs one model endpoint. If you have none:

- **IBM CurveBend** — ask the OIC team for a key and set `CURVEBENDER_API_KEY`, or paste it when the
  script asks.
- **IBM watsonx.ai** — you need an IBM Cloud API key (`Manage → Access (IAM) → API keys`) and a
  watsonx.ai project id (`Projects → your project → Manage`). Choose provider `2`.
- **OpenAI-compatible** — any endpoint that speaks `/chat/completions`; choose `3` and give its base
  URL and key.
- **Local Ollama** — install from <https://ollama.com>, run `ollama pull granite4.1:8b`, choose
  provider `4`. No key.
- **No model at all** — see the flow on the bundled demo with the deterministic stub:

  ```bash
  python3 -m oic_bench.cli init
  python3 -m oic_bench.cli all --yes
  ```

  It is plumbing, not evidence about a model.

At the provider question, answer `5` to print these options. A missing key prints them again.

## Quickstart (contributors)

```bash
python3 -m pip install -e .          # or just run `python3 -m oic_bench.cli`
oic-bench init                       # scaffold data/, results/, reports/, prereg/
oic-bench bed build                  # validate cases, graph, wiki, rules reference
oic-bench bed test                   # as-of rule, permitted views, token budget
oic-bench all --yes                  # WS1 -> WS2 -> WS3 -> WS4, ablation, placebo, score, report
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
oic-bench setup                      # asks for the use case, provider and credential, then verifies
oic-bench models list
oic-bench models add --local ollama:llama3.1
oic-bench models add --watsonx --key-env WATSONX_APIKEY --project <project-id>
oic-bench models add --openai-compatible https://example.invalid/v1 --key-env OPENAI_API_KEY
oic-bench all --yes --full           # every context x topology x model
oic-bench all --group local --group curvebend --no-group watsonx --full
oic-bench all --group local --full --fraction 0.25   # labelled fractional, never "full"
```

There are three selectable test-model groups, each independently on or off: `local` (Ollama),
`curvebend` (CurveBend / OpenAI-compatible) and `watsonx` (watsonx.ai). CurveBend stays the
primary generation path; the other groups feed the WS3/WS4 comparisons. A disabled group needs no
key, endpoint or model list, and an enabled group with a missing credential is skipped with a
reason in `results/selection.json` and the report, never invented as a run. With no `--group` flag,
every group present in `models.json` is enabled, which keeps existing workspaces working. On a TTY,
`oic-bench all` (and `python3 run.py`) asks one yes/no question per group.

The harness reads credentials only from environment variables or a gitignored `.env`. The cost cap
is hard and per process:

```bash
oic-bench run ws2 --cap-usd 2 --repeats 2
oic-bench run ws3 --timeout 600
```

`--timeout` overrides the per-model `timeout` in `models.json` for that process. A provider
timeout is retried once at 600 s and, if it still fails, counted as a failed case rather than a
wrong answer: it leaves the accuracy denominator and lowers coverage. Auth and HTTP errors are
never retried.

Remote backends use `urllib` from the standard library. The demo, the tests and the example report
never make a network call.

`oic-bench bed generate --description "..."` asks the configured model to write the bed, then
validates it: five or more cases, the four adversarial types, the action vocabulary, and agreement
between the two key engines. A policy declares between two and five actions; `--actions N` fixes
the count (three is the common case), otherwise the generator asks the model for as many as the
use case needs. It refuses a bed whose policy collapses every case to one decision. A small local
model may need several attempts; use a strong model for a first draft and review it.

### Pilot and main design profiles

Both `oic-bench all` and `python3 run.py` choose a design profile. The default is **pilot**, which
is explicitly exploratory. **Main** is opt-in and is refused unless its inputs are present and
consistent. On a TTY, the command asks which profile to use; `--design pilot|main` answers without
a prompt.

```bash
oic-bench all --yes --design pilot                 # default: any declared case count
oic-bench all --yes --design main                  # refuses if a precondition is missing
oic-bench all --yes --design main --force-main     # runs, labelled "main with unmet preconditions"
python3 run.py --design main                       # same rules for the team entrypoint
```

A **pilot** run accepts any declared case count, a `PROVISIONAL` gold key, all nine topologies,
selectable provider groups, and 1–5 temperature-0 technical repeats. Its report says
`pilot (exploratory)` and never claims the confirmatory main design.

A **main** run requires all of the following. Missing inputs are listed one by one, and the run is
refused rather than silently relabelled:

- **Sample.** At least 200 independent cases, or a pre-registered `n_cases` equal to the bed size
  plus a `power_analysis`. The report states the sample limit either way.
- **Signed gold key.** `data/gold_key.json` with `status: SIGNED`, a named `signed_by` (or
  `signature`), and a `cases` object covering every case with a `decision` and a `rule`.
  `PROVISIONAL` is not accepted for main.
- **Signed loss matrix.** `data/loss_matrix.json` with `status: SIGNED`, a named `signed_by`,
  `actions`, and `costs` with a non-negative number for every actual × predicted action pair. It may
  also be embedded in the signed gold key as `loss_matrix`.
- **Model manifest.** `data/model_manifest.json` with one entry per selected model and the fields
  `family`, `size`, `total_parameters`, `active_parameters`, `checkpoint`, and
  `quantization.local`. The report does not claim causal effects beyond this manifest.
- **Pre-registered protocol.** `prereg/protocol.json` with `status: PRE-REGISTERED`, the hypotheses
  `h1` (context), `h2` (scale association), `h3` (combination), an `analysis_plan`, the
  pre-registered `topologies`, and `technical_repeats: {"primary": 1, "fraction": 0.1}` (about 10%;
  5%–20% is accepted). The topology set must be the three required topologies
  (`single_call`, `plan_execute`, `verifier`) or be explicitly declared with
  `topologies_explicit: true`.
- **Temperature and repeats.** Temperature stays `0.0`: one primary repeat per case plus the
  declared technical-repeat subset.

A main run scores against the signed key's `decision` and `rule` for every case; a pilot keeps the
engine's `PROVISIONAL` key. Each run manifest records the key it actually used (`key_source`,
`key_status`, `key_path`, `key_note`), and `results/summary.json` reports the aggregate. The `KEY:`
badge follows the runs, not the precondition checklist, so a confirmatory label cannot sit on
engine-key scores; a mix of keys is reported as mixed and unrecorded provenance is never upgraded to
`signed`.

Every report — pilot, confirmatory, or forced main — includes the design profile, the full
precondition checklist with unmet items, the sample/saturation limits, the enabled and disabled
provider groups, context × model tables per group, the combination leaderboard, cost per correct
answer, tokens, latency p50/p95, and the local-TCO-versus-hosted-list-price basis. A pilot cannot
claim main; a main run cannot claim causality beyond its signed model manifest; and a forced main is
labelled exactly `main with unmet preconditions` everywhere.

## What is in the box

- **Frozen bed** — eight synthetic agriculture cases with evidence records (`id`, `kind`,
  `acquired_at`, `payload`). Adversarial types: missing source, stale source, conflicting sources,
  hypothetical question.
- **As-of rule, fail-closed** — a record acquired after the decision time is invisible to every
  representation; an unreadable timestamp means unavailable.
- **Four representations at one budget** — `A_raw`, `B_curated`, `C_wiki`, `D_graph`, ~2300 tokens
  with a deterministic ~4 chars/token estimate and a declared truncation marker.
- **Double answer key** — a deterministic rules engine writes gold; a second blind engine sees only
  the policy. Agreement is reported and the key stays `PROVISIONAL` until an expert signs it.
- **Nine topologies** — `single_call`, `react`, `plan_execute`, `supervisor`, `verifier`,
  `fixed_pipeline`, `reflexion`, `tree_of_thoughts`, `state_machine`. ReAct starts from a
  no-payload catalog and searches the permitted view; plan-execute runs typed steps; the
  supervisor uses role-scoped views; ToT is a two-level beam with scoring and pruning; the
  state machine uses an explicit transition table. The fidelity matrix in
  [`WORKSTREAMS.md`](WORKSTREAMS.md) says what each one is and is not. A verifier's
  unparseable verdict is fail-open, consistently.
- **Honest baselines** — `always_no_intervention`, `always_escalate`, `always_intervene`, and the
  deterministic rules engine declared as a **circular design premise**.
- **Artifacts** — CSV per case, `raw.jsonl` with per-step prompt/output hashes and notes, and
  manifest JSON per run (model, cost, fingerprint over bed+code, git commit, timestamp). Failed
  and capped runs are kept.
- **Statistics** — exact two-tailed McNemar on correct-only discordant pairs, a paired 95%
  confidence interval for the difference and a pilot sample-size warning below 50 pairs;
  key-sensitivity rescoring under perturbed gold keys, with a statement about whether the ranking
  survives. A raw percentage-point spread is never reported as a result.
- **Gold coverage** — a generated bed must use every declared action as a gold decision (twice when
  the non-trap cases can supply it); the generator retries and then refuses rather than writing a
  skewed bed. This holds for any two-to-five action policy. `bed test` shows the distribution, and
  the design preconditions carry the check.
- **Report** — one offline HTML file: executive brief, design profile with its precondition checklist
  and unmet items, Workstreams WS1–WS4, the enabled/disabled test-model groups with the reason for
  every skipped model, ingestion effort, interactive explorer, where the advantage lives, context ×
  model views per provider group with correct / decision+rule in every cell, a combination
  leaderboard over context × topology × model (not only marginal winners) carrying correct,
  decision+rule, rule cited, safe, needless escalations and missed decisive actions, a **safe is not
  useful** table that ties the caveat to those counts, the full model × topology table with
  coverage, cost per correct answer both per cell and per provider group (local marginal compute
  $0 plus the unmeasured local TCO vs a dated hosted list price), tokens, steps, latency p50/p95
  with the measurement protocol, and the mandatory caveats. A pilot is labelled
  exploratory, a forced main is labelled with its unmet preconditions, and a fractional design is
  labelled fractional everywhere; it is never called full.

## Philosophy

Context engineering is easy to sell and hard to measure. This harness tries to make the honest
comparison boring:

1. Freeze the facts. If the bed can change between runs, no comparison means anything.
2. Make time travel impossible. The as-of rule is the single most important fairness rule.
3. Hold the budget constant. A bigger context is not a better representation.
4. Keep the reasoner away from raw evidence. It sees a permitted view, not the case file.
5. Separate the key from the reasoner. Gold is computed before any model runs.
6. Report the floors. `always_escalate` maxes safety and solves nothing: the report counts its
   needless escalations and its missed decisive actions next to `safe`.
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
9. **Statistics** — exact two-tailed McNemar on correct-only discordant pairs, paired confidence
   interval and pilot sample-size warning; key-sensitivity mode. Gold coverage is checked before a
   generated bed is written.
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

## What this is not

- It is not the full study. One worked example is committed (Physical AI: seven cases in the bed,
  one local model; the committed report is an earlier six-case run). WS2 is measured, WS3 is
  partial, WS4 is not run.
- It is not the IBM stack. There is no watsonx.data, OpenRAG or Orchestrate integration; the remote
  backends are plain HTTP.
- It is not an expert-signed key. The gold stays `PROVISIONAL` until a domain expert signs it.
- It is not a benchmark with statistical power. Six cases and one model show the machinery and a
  direction, not a conclusion.

## Use cases

- **Agriculture (bundled demo):** `data/cases/` and `data/policy.json`.
- **Physical AI — part substitution in kit assembly:** `examples/use-cases/physical-ai/`.
  A non-agricultural bed with `substitute` / `reject` / `escalate` and a missing process flow.

## A thank-you

This repository is a small thank-you to the OIC team at the end of 2026. Read
[`THANK-YOU.md`](THANK-YOU.md). The worked example is
[`examples/use-cases/physical-ai/report.html`](examples/use-cases/physical-ai/report.html): the bed
has seven cases; the committed report is an earlier six-case run with one local model. WS2 is
measured and WS3 is partial. The key stays provisional.

## License

MIT. See [`LICENSE`](LICENSE).
