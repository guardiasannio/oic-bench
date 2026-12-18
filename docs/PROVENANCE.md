# Provenance and review

This repository is the **source of truth** for `oic-bench`. The work was produced here by an
OpenFabriq factory run, and the review of that work belongs here too.

## Where this work comes from

| Item | Value |
|---|---|
| Repository | `guardiasannio/oic-bench` |
| Factory | `openfabriq/factory.yaml` — agent `builder`, automation `build` |
| Run | `mxsy58ca-f6c3` (OpenFabriq, 2026-12-18) |
| Pull request | `#2`, branch `openfabriq/1-mxsy58ca-f6c3` |
| Issue | `#1` |
| Canonical specification | [`docs/oic-bench-spec.md`](oic-bench-spec.md) |
| Acceptance gate | `scripts/check.sh` |

## Where review comments belong

Review comments, ChatGPT answers, follow-up findings and the decision to merge belong on
**this repository**, on pull request `#2` and issue `#1`.

Do not route them to `guardia-dashboard` or to another project's review thread. That repository is
a different product, with different gates, a different answer key and different data. A finding
written there does not apply here, and a fix merged there does not change this code.

## What is generated, and what is evidence

- `examples/example-report.html` is generated from the bundled demo bed with the deterministic
  `stub` backend. It demonstrates the machinery and the report format; it is **not** evidence about
  any language model.
- `results/`, `reports/`, `prereg/` and `data/derived/` are runtime artifacts and are gitignored.
  A run's manifest carries the harness fingerprint, the git commit and the cost, so every number in
  the example report can be traced to a run directory.
- The gold key is written by the rules engine in `data/policy.json` and cross-checked by a blind
  validator. It is `PROVISIONAL` until a domain expert signs it. The rules engine baseline is
  circular by construction: it is the same policy that writes the key.

## What this repository is not

It is not the IBM Fleet Management demo, and it is not the GuardIA dashboard. Those live in
`guardiasannio/ibm-fleet-demo` and `guardiasannio/guardia-dashboard` respectively. A change here
does not touch either of them.
