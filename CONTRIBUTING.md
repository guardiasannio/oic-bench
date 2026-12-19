# Contributing

## Development setup

No dependencies are required for the core.

```bash
python3 --version        # 3.10 or newer
python3 -m unittest discover -s tests -v
bash scripts/check.sh
```

## Rules

- Standard library only for the core. Remote backends may use `urllib`; `httpx` is optional.
- No credentials in code, tests, commits, logs or manifests. Use environment variable names.
- A test fixture that needs a fake key composes it from pieces, so scanners do not flag it.
- Run `python3 scripts/check_secrets.py --all` before pushing.
- The ten design rules in [`docs/oic-bench-spec.md`](docs/oic-bench-spec.md) are not optional.
  Propose a change in an issue before deviating.
