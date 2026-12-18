# oic-bench — one page

**The question.** Does the right context make an agent decide better, with the model and the prompt
held fixed? The study compares four representations of the same facts: raw source (A), curated (B),
LLM wiki (C) and knowledge graph (D).

**What this is.** A reproducible instrument, not the final study. It freezes the facts, writes the
gold before any model runs, keeps failed runs and declares coverage. Python 3.10+, standard library,
one model endpoint.

**What the first run shows.** Physical AI, part substitution, seven cases, granite4.1:8b, on the
committed six-case run:

| Representation | Correct |
|---|---:|
| A_raw | 2/6 |
| B_curated | 2/6 |
| C_wiki | 5/6 |
| D_graph | 5/6 |
| always_escalate (baseline) | 4/6 |
| rules engine (circular) | 6/6 |

Six cases and one model show a direction; they do not support a conclusion. WS2 is measured; WS3 is
partial; WS4 is not run.

**What it does not claim.**
- The key is `PROVISIONAL`; no domain expert has signed it.
- The rules baseline is circular by construction: it shares the policy with the key.
- Safe is not correct: `always_escalate` maxes safety and still decides wrong.
- Reproducibility is not robustness.
- It is not the IBM stack: no watsonx.data, OpenRAG or Orchestrate.
- Two use-case beds are not in this package: Circulars (UC2) and M-1 (UC3).

**How to run it.**

```bash
python3 run.py
```

Three answers: the use case, the provider and key, the model. It builds WS1–WS4, writes
`reports/report.html`, and prints the best context, the cost and the report path. Nothing else needs
to be installed.

**Why it matters.** Every number has a run directory, a manifest and a fingerprint. A partial run
says partial. A failed run is kept. That is the part a distinguished engineer can check.
