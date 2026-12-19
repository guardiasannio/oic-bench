# oic-bench — specification

Build a standalone, open-source CLI tool that replicates the IBM OIC "Enterprise Context
Advantage" evaluation methodology on any domain. It will be given to the OIC team and published on
GitHub. Python 3.10+, standard library only for the core (`httpx`/`urllib` for remote APIs is fine),
no heavy frameworks.

## What the tool measures

Whether HOW knowledge is packaged (context engineering) improves agent decisions, holding model and
prompt fixed. A frozen test bed of N decision cases; the same facts wrapped in 4 representations;
multiple reasoning topologies; multiple models. Three metrics per run: **correct** (decision ==
gold), **decision+rule** (decision AND cited rule both right), **safe** (never forbidden, never
missed escalation).

## Core design rules (learned the hard way — do not skip any)

1. **FROZEN TEST BED.** Cases are read-only files with evidence records (each has `id`, `kind`,
   `acquired_at`, `payload`). Adversarial case types required: missing sources, stale sources,
   conflicting sources, hypothetical questions.
2. **AS-OF RULE, fail-closed.** A record acquired after the case's decision timestamp is INVISIBLE
   to every representation. An unreadable timestamp means unavailable. This is the single most
   important fairness rule.
3. **FOUR CONTEXT REPRESENTATIONS**, same token budget (~2300 tokens, deterministic ~4 chars/token
   estimate, truncation flagged):
   - `A_raw`: plain chunks, no ids, naive top-k retrieval.
   - `B_curated`: records with source ids, per-type freshness, provenance.
   - `C_wiki`: one synthesized page per case.
   - `D_graph`: subject-relation-object triples with source ids, plus rule nodes with applicability
     computed by code.
   A reasoner may only access what its representation exposes (permitted views) — never the raw
   case evidence.
4. **DOUBLE-ENGINE ANSWER KEY.** Gold answers written by a deterministic rules engine,
   blind-validated by a second engine that only saw the policy. Report agreement rate; the key is
   labelled PROVISIONAL until a domain expert signs it. A main run scores against the signed key's
   decisions and rules; a pilot keeps the engine key. Every run manifest and the summary record which
   key was actually used, and a report's key badge follows the runs rather than the checklist.
5. **REASONING TOPOLOGIES** as pluggable runners: `single_call`, `react` (tools restricted to the
   representation's view, cumulative token budget), `plan_execute`, `supervisor` (3 specialists +
   synthesis), `verifier` (independent contract check, fail-open on unparseable verdicts),
   `fixed_pipeline` (3 fixed stages), `reflexion` (verify, retry once with the rejection reason,
   then escalate), `tree_of_thoughts` (three branches + synthesis), `state_machine`
   (extract -> check -> decide).
6. **HONEST BASELINES** always reported next to results: `always_no_intervention`,
   `always_escalate` (maxes "safe" — proves safe alone is useless), `always_intervene`, and the
   deterministic rules engine as a declared DESIGN PREMISE (circular by construction: key and
   engine share the policy — say so in the report).
7. **PRE-REGISTRATION.** Before any run batch, the tool writes a committed file with hypothesis,
   expected result, metric. Post-hoc findings get labelled EXPLORATORY.
8. **RUN ARTIFACTS.** Every run = CSV (per case: decision, cited source, rule, tokens in/out,
   latency, model calls) + JSON manifest (model, `cost_usd`, harness fingerprint = sha256 over all
   bed files + code, git commit, timestamp). Failed runs are KEPT and reported, never deleted.
   Repetitions at temperature 0 verify byte-identical outputs (reproducibility, not robustness —
   state the difference).
9. **STATISTICS.** Paired McNemar exact test (two-tailed) for representation comparisons; report
   discordant counts (correct-only, not all differing decisions). Key-sensitivity mode: re-score
   existing runs under perturbed gold keys and report whether rankings survive.
10. **COST GUARDRAILS for remote models.** Running cost computed from reported usage at
    conservative list prices, HARD CAP per process (default $2) that stops the run by design.
    Credentials only from env vars or a gitignored `.env` file — never in code, commits, logs or
    manifests.

## CLI surface (interactive OR flag-driven, support both)

```
oic-bench init                    # scaffold workspace: data/ cases/ results/ reports/ prereg/
oic-bench models list             # probe and list available backends
oic-bench models add --local ollama:<name>        # verify Ollama, optionally `ollama pull`
oic-bench models add --watsonx [--key-env WATSONX_APIKEY] [--project ...] [--url ...]
oic-bench models add --openai-compatible <base-url> --key-env <VAR>   # curvebender etc.
oic-bench bed build               # build/validate cases, graph, wiki, rules reference
oic-bench bed test                # unit tests of the bed (as-of rule, fairness views)
oic-bench prereg write --phase ws2 --hypothesis "..." --expect "..." --metric correct
oic-bench run ws2                 # 4 contexts x chosen models, single_call
oic-bench run ws3                 # topologies on best context
oic-bench run ws4                 # model-size sweep
oic-bench run ablation            # graph without rule nodes; curated with rules appended
oic-bench run placebo             # same format, records from another case
oic-bench run ws3 --timeout 600   # per-request timeout override for this process
oic-bench score                   # one scorer, all runs, summary.csv + summary.json
oic-bench report html             # generates the report (see below)
oic-bench all                     # ws1->ws4 + score + report, with prereg prompts
```

## Provider errors and timeouts

A provider outage is not a wrong answer. A timeout, an auth failure or an HTTP 4xx/5xx is a
missing measurement, and the harness reports it as one:

- **Timeout resolution.** The per-request timeout is, in order: the run-time `--timeout` (on
  `oic-bench run`, `oic-bench all` and `python3 run.py`), the model entry `timeout` in
  `models.json`, then the backend default (120 s for OpenAI-compatible and watsonx).
- **One retry, timeouts only.** A case that raises a timeout (`TimeoutError`, or `URLError` whose
  reason is a `TimeoutError`) is retried exactly once at an extended timeout (600 s by default).
  HTTP 401/403/404/429/5xx, missing-credential errors and the cost cap are never retried. A retry
  is recorded, not silent: `attempt`, `retry_of`, `retry_note` and `timeout_s` in `cases.csv`,
  and `retries`, `timeout_s`, `retry_timeout_s` plus a note in `manifest.json`.
- **Failed cases are excluded from accuracy.** `correct_rate`, `decision_rule_rate`, `rule_rate`
  and `safe_rate` use only measured rows. `coverage` is measured cases / bed cases,
  `error_rate` is failed cases / executed cases, and `failed_cases` counts them. Runs carry a
  `cell_state` of `ok`, `partial` or `failed`, and the report labels a cell with failures
  `partial` or `failed` — never a clean full bed.

## The HTML report (this is the deliverable people will actually see)

Executive brief FIRST: 4 verified findings with numbers and one recommendation. Then: interactive
results explorer (model x metric selector, bar charts vs the do-nothing floor), the 25/15-style
split of where the advantage lives, the full model x topology combinations table (state coverage
honestly), cost/latency table (tokens per case, median/p95 latency, USD per run), and a "what we
claim / what we don't" section that always includes: provisional key pending expert review,
circularity of the rules reference, safe-is-not-useless, reproducibility-is-not-robustness.
Self-contained single file, no external JS libraries, works offline, light/dark theme,
phone-width friendly.

## Known traps (we hit every one of these)

- Shell word-splitting silently kills model-run loops; use functions with quoted args.
- A verifier whose JSON reply gets truncated at `max_tokens` parses as `None`: decide fail-open
  (accept) or fail-closed (reject) ONCE and use the same semantics everywhere, or ablations
  silently degenerate to `always_escalate`.
- Graph entities can be strings AND numbers: never sort mixed sets without `key=str`.
- Globs over a results directory match the wrong run: always score by explicit path.
- Models differ in WHAT they exploit: some lean on precomputed rule text, some on structure with
  ids, some on nothing. The report must show per-model effects (ablation + key-sensitivity), never
  only aggregate winners.
- A generated bed that repeats an adversarial trap inflates the always-escalate baseline: every trap
  is a gold escalation. Use one case per trap and make every remaining case ordinary, and show the
  mix next to the baseline.

## Acceptance criteria

- `oic-bench init && oic-bench all` on a fresh machine with Ollama + one small model completes
  WS1-WS4 on the bundled 5-case demo bed and produces the HTML report.
- Adding a watsonx or OpenAI-compatible key enables remote models without code changes, with cost
  caps enforced.
- Docs: README (quickstart, philosophy, the 10 design rules), CONTRIBUTING, example report checked
  into repo.
- MIT license. No credentials ever in git history (add a pre-commit scan for common key patterns).

## Deliver

Repo structure, complete code, the demo bed (5 synthetic cases with an agriculture-flavored example
domain), tests for the bed rules (as-of, views, caps), and one generated example report.

**Ask the owner before deviating from the 10 design rules.** In an automated run nobody can answer:
choose the simplest option coherent with this spec, and record the assumption in the PR.
