"""Small standard-library helpers shared by the harness."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_json(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path | str, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_text(path: Path | str, value: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8")


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug or "run"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_files(root: Path) -> Iterable[Path]:
    package = root / "oic_bench"
    if package.is_dir():
        for path in sorted(package.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        yield pyproject


def _bed_files(data_dir: Path) -> Iterable[Path]:
    policy = data_dir / "policy.json"
    if policy.is_file():
        yield policy
    cases = data_dir / "cases"
    if cases.is_dir():
        for path in sorted(cases.glob("*.json")):
            yield path


def harness_fingerprint(root: Path, data_dir: Path | None = None) -> str:
    """sha256 over the frozen bed files plus the harness source.

    Paths are included so a rename changes the fingerprint. Missing files are
    simply not part of the digest.
    """
    root = Path(root)
    data_dir = Path(data_dir) if data_dir else root / "data"
    digest = hashlib.sha256()
    entries: list[tuple[str, Path]] = []
    for path in _bed_files(data_dir):
        entries.append((f"bed/{path.relative_to(data_dir).as_posix()}", path))
    for path in _code_files(root):
        entries.append((f"code/{path.relative_to(root).as_posix()}", path))
    for label, path in sorted(entries, key=lambda item: item[0]):
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(b"<unreadable>")
        digest.update(b"\0")
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout.strip() or "unknown"


def load_dotenv(path: Path) -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file without changing os.environ.

    The caller decides whether to use the values. Values are never written to
    manifests, logs or reports.
    """
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def env_value(name: str, workspace: Path | None = None) -> str | None:
    if name in os.environ and os.environ[name]:
        return os.environ[name]
    if workspace is not None:
        return load_dotenv(workspace / ".env").get(name) or None
    return None


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)
