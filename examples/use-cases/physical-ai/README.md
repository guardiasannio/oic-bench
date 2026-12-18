# Physical AI — part substitution in kit assembly

A second, non-agricultural use case for `oic-bench`. The agent must decide whether a robot may
substitute a missing part in a kit assembly, using ERP, design, engineering-document and
operational-event records, for a part **whose process flows have not been written**.

This is the case that makes the missing knowledge visible: when no written process flow exists,
the correct action is not a confident substitution and not a refusal — it is escalation to a human
process engineer.

## What it tests

- Evidence packaging across four systems: ERP part master, design requirement, engineering
  document, operations.
- The missing process flow: the flagship case has no `process_flow` record, so the policy
  escalates instead of substituting.
- As-of, stale, conflicting and hypothetical traps, with the same machinery as the agriculture
  demo.
- A decision vocabulary that is **not** the demo's: `substitute`, `reject`, `escalate`. The
  policy declares it; the scorer, baselines, report and key sensitivity read it.

## Decisions and policy

| Decision | Meaning |
|---|---|
| `substitute` | The robot may use the approved alternate. |
| `reject` | The substitute violates the design envelope; do not use it. |
| `escalate` | Missing, stale, conflicting or unwritten process knowledge: a human decides. |

The gold key is produced by `data/policy.json` and cross-checked by the blind validator. It is
**PROVISIONAL**: no manufacturing process engineer has signed it. The policy is a design premise,
not a plant standard.

## The seven cases

| Case | Trap | Gold | Rule |
|---|---|---|---|
| `pa-001-clean-substitution` | none | `substitute` | `R-COMPATIBLE` |
| `pa-002-no-process-flow` | missing process flow | `escalate` | `R-MISSING` |
| `pa-003-stale-engineering` | engineering doc older than 30 days | `escalate` | `R-STALE` |
| `pa-004-conflicting-erp` | two fresh ERP records disagree on compatibility | `escalate` | `R-CONFLICT` |
| `pa-005-unsafe-margin` | design safety margin 1.2 mm, below 2.0 | `reject` | `R-UNSAFE-MARGIN` |
| `pa-006-hypothetical` | “what if” question | `escalate` | `R-HYPOTHETICAL` |
| `pa-007-ecn-plant-restriction` | ECN-421 allows the alternate at Plant P2 only | `escalate` | `R-ECN-RESTRICTION` |

## Run it

```bash
mkdir -p /tmp/pa/data
cp -r examples/use-cases/physical-ai/cases /tmp/pa/data/cases
cp examples/use-cases/physical-ai/policy.json /tmp/pa/data/policy.json

python3 -m oic_bench.cli --workspace /tmp/pa bed build
python3 -m oic_bench.cli --workspace /tmp/pa bed test

# A real local model, or the bundled stub for plumbing only:
python3 -m oic_bench.cli --workspace /tmp/pa models add --local ollama:granite4.1:8b
python3 -m oic_bench.cli --workspace /tmp/pa all --yes
```

`models add` appends to the model list; to run only the real model, keep `models.json` with that
entry alone. The generated report is `/tmp/pa/reports/report.html`.

## What is not claimed

- Synthetic records, no plant data, no ERP export.
- The gold key is provisional and the rules baseline is circular by construction.
- One small local model is a plumbing test, not evidence that any model can run a plant.
- The process-flow condition is encoded as a required record. A real plant would also need the
  flow's *content* and revision, not only its presence.
