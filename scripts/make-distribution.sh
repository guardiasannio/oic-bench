#!/usr/bin/env bash
# Build the folder that goes into the OIC repository on IBM GitHub Enterprise.
# The archive has one top-level directory: oic-bench/.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="$(cd "$ROOT" && python3 -c 'import oic_bench; print(oic_bench.__version__)' 2>/dev/null || echo 0.1.0)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

DEST="$STAGE/oic-bench"
mkdir -p "$DEST" "$ROOT/dist"

# The team-facing package: no OpenFabriq, no Git history, no runtime artifacts.
cp -R "$ROOT/oic_bench" "$DEST/"
cp "$ROOT/run.py" "$ROOT/pyproject.toml" "$ROOT/README.md" "$ROOT/WORKSTREAMS.md" \
   "$ROOT/THANK-YOU.md" "$ROOT/EXECUTIVE-BRIEF.md" "$ROOT/CONTRIBUTING.md" "$ROOT/LICENSE" \
   "$ROOT/.gitignore" "$ROOT/.env.example" "$ROOT/.pre-commit-config.yaml" "$DEST/"

mkdir -p "$DEST/scripts" "$DEST/docs" "$DEST/examples" "$DEST/tests" "$DEST/data"
cp "$ROOT/scripts/check.sh" "$ROOT/scripts/check_secrets.py" "$DEST/scripts/"
cp "$ROOT/docs/oic-bench-spec.md" "$ROOT/docs/PROVENANCE.md" "$DEST/docs/"
cp -R "$ROOT/examples/." "$DEST/examples/"
cp -R "$ROOT/tests/." "$DEST/tests/"
cp -R "$ROOT/data/cases" "$DEST/data/cases"
cp "$ROOT/data/policy.json" "$DEST/data/policy.json"

find "$DEST" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "$DEST" -type f \( -name '*.pyc' -o -name '.env' -o -name 'models.json' \) -delete
rm -rf "$DEST/results" "$DEST/reports" "$DEST/prereg" "$DEST/data/derived" "$DEST/openfabriq"

ARCHIVE="$ROOT/dist/oic-bench-$VERSION.tar.gz"
tar -czf "$ARCHIVE" -C "$STAGE" oic-bench
if command -v zip >/dev/null 2>&1; then
  (cd "$STAGE" && zip -qr "$ROOT/dist/oic-bench-$VERSION.zip" oic-bench)
fi

echo "built: $ARCHIVE"
[ -f "$ROOT/dist/oic-bench-$VERSION.zip" ] && echo "built: $ROOT/dist/oic-bench-$VERSION.zip"
