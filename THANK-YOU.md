# Thank you

This repository is a small thank-you to the OIC team — Consulting, Research and Technology — at the
end of 2026.

The study asks a hard question: does the right context make an agent decide better, and at what
cost? This repository is the instrument, not the answer. It freezes the facts, wraps them in four
representations, writes the key before any model runs, and reports what the numbers do and do not
support.

It is deliberately small and reproducible: Python 3.10+, standard library, no build, no network in
the demo. It ships with one worked example — Physical AI, part substitution in kit assembly — and
with the limits of a first run: six cases, one local model, WS2 measured, WS3 partial, key
PROVISIONAL.

If you try one thing:

```bash
python3 -m oic_bench.cli init
python3 -m oic_bench.cli all --yes
open reports/report.html
```

If you have a model you trust, `oic-bench setup` asks for it, verifies it, and keeps the credential
in a gitignored `.env`.

The four representations are the ones in the sponsor readout: raw source, curated, LLM wiki and
knowledge graph. The workstreams are the study's: WS1 bed, WS2 context, WS3 topology, WS4 model
size. The report states which of them were measured and which were not.

Thank you for the work you put into the study.

— Angelo
