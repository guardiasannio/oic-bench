# Import into IBM GitHub Enterprise

Destination: `https://github.ibm.com/oic/oic-i-enterprise-context-advantage`

## Folder name

Use **`oic-bench/`**.

The CLI is `oic-bench`, the README, the report, the manifest and the provenance all use that name.
A different folder name (`oic-test-run`, for example) breaks every command in the quickstart. If the
folder must carry the study name, `enterprise-context-bench/` is the only reasonable alternative, and
the README title and the CLI name should change with it. Recommendation: keep `oic-bench/`.

## What to copy

The release asset `oic-bench-0.1.1.tar.gz` (or `.zip`) contains one top-level directory,
`oic-bench/`. Copy that directory into the root of the IBM repository:

```
oic-i-enterprise-context-advantage/
  oic-bench/
    run.py
    oic_bench/
    pyproject.toml
    README.md
    WORKSTREAMS.md
    THANK-YOU.md
    EXECUTIVE-BRIEF.md
    APPROACH.html
    examples/
    tests/
    data/
    scripts/
    docs/
```

Do **not** copy:

- `openfabriq/` — how this repository was built, not how the team uses it;
- `.git/`, `results/`, `reports/`, `prereg/`, `data/derived/` — runtime artifacts;
- `.env`, `models.json` — local credentials and model configuration.

## How the team runs it

```bash
cd oic-bench
python3 run.py
```

It asks for the use case, the provider and key, and the model. It builds WS1–WS4, writes
`reports/report.html`, and prints the three results. Python 3.10+ and one model endpoint are the
only requirements. No OpenFabriq, no repository governance, no CI.

## Verification before the copy

```bash
cd oic-bench
bash scripts/check.sh        # 66 tests, self-contained reports, clean secret scan
python3 run.py --help        # the three-question entrypoint
```
