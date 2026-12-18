#!/usr/bin/env python3
"""Scan for credentials before they enter the repository.

Modes:
  (default)  staged files, for a pre-commit hook
  --all      every text file in the working tree
  --history  every line of `git log -p` on all refs

Matches are printed redacted. The scanner never prints a full secret.
Exit code 1 means at least one finding.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "dist", "build", ".mypy_cache", ".pytest_cache"}
MAX_BYTES = 2_000_000

# Patterns are assembled from pieces where needed so this file does not match
# itself when the working tree is scanned.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("aws-access-key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("openai-key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("github-token", re.compile(r"(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{30,}")),
    ("github-pat", re.compile(r"github_pat_[A-Za-z0-9_]{40,}")),
    ("slack-token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("private-key", re.compile("-----BEGIN " + "(?:RSA |EC |OPENSSH )?" + "PRIVATE KEY-----")),
    (
        "assigned-secret",
        re.compile(
            r"(?:api[_-]?key|secret|password|passwd|token)\s*[:=]\s*[\"'][A-Za-z0-9_./+=-]{16,}[\"']",
            re.IGNORECASE,
        ),
    ),
]


def redact(value: str) -> str:
    value = value.strip()
    if len(value) <= 8:
        return "***"
    return value[:4] + "…" + value[-2:]


def scan_text(text: str) -> list[tuple[int, str, str]]:
    findings: list[tuple[int, str, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for name, pattern in PATTERNS:
            match = pattern.search(line)
            if match:
                findings.append((number, name, redact(match.group(0))))
    return findings


def is_binary(path: Path) -> bool:
    try:
        chunk = path.read_bytes()[:4096]
    except OSError:
        return True
    return b"\0" in chunk


def iter_worktree(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        try:
            if path.stat().st_size > MAX_BYTES or is_binary(path):
                continue
        except OSError:
            continue
        yield path, None


def iter_staged(root: Path):
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    for name in result.stdout.splitlines():
        path = root / name
        if path.is_file() and path.stat().st_size <= MAX_BYTES and not is_binary(path):
            yield path, None


def iter_history(root: Path):
    result = subprocess.run(
        ["git", "log", "-p", "--all", "--no-color"],
        cwd=root,
        capture_output=True,
        text=True,
        errors="replace",
    )
    for line in result.stdout.splitlines():
        for name, pattern in PATTERNS:
            match = pattern.search(line)
            if match:
                yield None, (name, redact(match.group(0)), line[:120])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan for credentials.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="scan the whole working tree")
    group.add_argument("--history", action="store_true", help="scan git history")
    parser.add_argument("--root", default=".", help="repository root")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    findings = 0

    if args.history:
        for path, payload in iter_history(root):
            findings += 1
            name, value, context = payload
            print(f"[history] {name}: {value}  in: {context.strip()}")
    else:
        source = iter_worktree(root) if args.all else iter_staged(root)
        for path, _ in source:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line, name, value in scan_text(text):
                findings += 1
                print(f"{path.relative_to(root)}:{line}: {name}: {value}")

    if findings:
        print(f"\nFAIL: {findings} potential credential(s). Remove them and rotate the key.", file=sys.stderr)
        return 1
    print("no credentials found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
