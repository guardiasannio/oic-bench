#!/usr/bin/env bash
# Acceptance gate for oic-bench. Do not edit to make it pass:
# if this check is wrong, say so in the pull request.
set -u

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

PY=""
for candidate in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
      PY="$candidate"
      break
    fi
  fi
done
[ -n "$PY" ] || fail "Python 3.10+ not found"
echo "python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"

# 1. Required files
for file in pyproject.toml README.md CONTRIBUTING.md LICENSE scripts/check_secrets.py; do
  [ -f "$file" ] || fail "missing required file: $file"
done
grep -qi "MIT" LICENSE || fail "LICENSE is not MIT"
[ -d data/cases ] || fail "missing data/cases"
[ "$(find data/cases -name '*.json' | wc -l | tr -d ' ')" -ge 5 ] || fail "need at least 5 demo cases"
[ -f data/policy.json ] || fail "missing data/policy.json"
[ -f examples/example-report.html ] || fail "missing examples/example-report.html"

# 2. No core dependencies
"$PY" - <<'EOF' || fail "core dependencies must be empty"
import sys
try:
    import tomllib
except ImportError:
    sys.exit(0)  # Python 3.10: the acceptance machine here has 3.11+
data = tomllib.load(open("pyproject.toml", "rb"))
deps = data.get("project", {}).get("dependencies", [])
if deps:
    print("core dependencies found:", deps, file=sys.stderr)
    sys.exit(1)
EOF

# 3. The test suite exists and is not empty
"$PY" - <<'EOF' || fail "the test suite is missing or has fewer than 12 tests"
import sys
import unittest
try:
    suite = unittest.TestLoader().discover("tests")
except Exception as exc:  # noqa: BLE001
    print(f"cannot discover tests: {exc}", file=sys.stderr)
    sys.exit(1)
count = suite.countTestCases()
print(f"tests found: {count}")
if count < 12:
    sys.exit(1)
EOF

"$PY" -m unittest discover -s tests -v || fail "unit tests failed"

# 4. End-to-end on the bundled demo bed, offline stub backend
WS="$(mktemp -d 2>/dev/null || mktemp -d "${TMPDIR:-/tmp}/oic-bench-check.XXXXXX" 2>/dev/null || mktemp -d "${PWD}/.oic-bench-check.XXXXXX")"
[ -n "$WS" ] || fail "cannot create a temporary workspace"
cleanup() { rm -rf "$WS"; }
trap cleanup EXIT

"$PY" -m oic_bench.cli --workspace "$WS" init || fail "init failed"
"$PY" -m oic_bench.cli --workspace "$WS" bed build || fail "bed build failed"
"$PY" -m oic_bench.cli --workspace "$WS" bed test || fail "bed test failed"
"$PY" -m oic_bench.cli --workspace "$WS" all --yes || fail "all failed"

[ -f "$WS/reports/report.html" ] || fail "the run did not produce reports/report.html"
"$PY" - "$WS/reports/report.html" <<'EOF' || fail "the generated report is not self-contained or lacks the brief"
import re
import sys
html = open(sys.argv[1], encoding="utf-8").read()
if not re.search(r"Executive brief", html, re.I):
    print("missing executive brief", file=sys.stderr)
    sys.exit(1)
if re.search(r'<(script|link|img|iframe)[^>]+(src|href)\s*=\s*["\']https?://', html, re.I):
    print("report loads a remote resource", file=sys.stderr)
    sys.exit(1)
print("generated report: self-contained")
EOF

"$PY" - examples/example-report.html <<'EOF' || fail "examples/example-report.html is not self-contained or lacks the brief"
import re
import sys
html = open(sys.argv[1], encoding="utf-8").read()
if not re.search(r"Executive brief", html, re.I):
    print("missing executive brief", file=sys.stderr)
    sys.exit(1)
if re.search(r'<(script|link|img|iframe)[^>]+(src|href)\s*=\s*["\']https?://', html, re.I):
    print("report loads a remote resource", file=sys.stderr)
    sys.exit(1)
print("example report: self-contained")
EOF

# 5. No credentials in the tree or in git history
"$PY" scripts/check_secrets.py --all || fail "credentials found in the working tree"
"$PY" scripts/check_secrets.py --history || fail "credentials found in git history"

# 6. The report tells the truth
"$PY" - <<'EOF' || fail "the report is missing one of the mandatory caveats"
import sys
html = open("examples/example-report.html", encoding="utf-8").read().lower()
required = {
    "provisional": "provisional",
    "circularity": "circular",
    "safe is not correct": "safe",
    "reproducibility is not robustness": "robustness",
}
missing = [name for name, needle in required.items() if needle not in html]
if missing:
    print("missing caveats:", ", ".join(missing), file=sys.stderr)
    sys.exit(1)
print("report caveats: present")
EOF

echo "PASS: oic-bench acceptance gate"
